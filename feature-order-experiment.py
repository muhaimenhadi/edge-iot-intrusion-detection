import argparse
import csv
import gc
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import re
from types import SimpleNamespace
from decimal import Decimal

from datetime import datetime
from pathlib import Path

import numpy as np

DATASETS = ('ton_iot', 'edge_iiot')
MODELS = ('cnn_gru', 'cnn_lstm', 'cnn', 'cnn_width_matched')
ORDERS = ('original', 'permutation_1', 'permutation_2')
SEED = 7
ORDER_SEEDS = (31416, 31417)
SPLITS = ('train', 'validation', 'test')
CEILINGS = (0.001, 0.01, 0.05)

def write_rows(path, rows):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as file:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)

def architecture(tf, build_model, width, name):
    source = build_model(width)
    layers = []
    for layer in source.layers:
        if isinstance(layer, tf.keras.layers.GRU):
            if name == 'cnn_width_matched':
                layers.append(tf.keras.layers.Conv1D(layer.units, 1, padding='same',
                                                     activation='tanh', name='pointwise_control'))
            if name != 'cnn_gru':
                continue
        if isinstance(layer, tf.keras.layers.LSTM) and name != 'cnn_lstm':
            continue
        layers.append(layer.__class__.from_config(layer.get_config()))
    result = tf.keras.Sequential(layers)
    result.build((None, width, 1))
    return result

def read_splits(folder, smoke):
    manifest = json.loads((folder / 'manifest.json').read_text())
    if manifest['preprocessing_version'] != 3 or manifest['split_mode'] != 'grouped':
        raise ValueError('Expected archived grouped preprocessing version 3.')
    data = {}
    for split in SPLITS:
        with np.load(folder / (split + '.npz')) as source:
            x, y, ids = source['X'], source['y'], source['source_row']
        if smoke:
            take = np.concatenate([np.flatnonzero(y == c)[:16] for c in (0, 1)])
            x, y, ids = x[take], y[take], ids[take]
        data[split] = (x, y, ids)
    return manifest, data

def operating_points(negative_scores):
    scores = np.sort(negative_scores)
    for ceiling in CEILINGS:
        allowance = int(np.floor(ceiling * len(scores)))

        boundary = scores[-allowance - 1]
        yield f'validation_fpr_{ceiling:g}', float(np.nextafter(np.float64(boundary), np.inf))

def paired_interval(reference, current, rng):

    change = current.astype(int) - reference.astype(int)
    probabilities = np.bincount(change + 1, minlength=3) / len(change)
    samples = rng.multinomial(len(change), probabilities, size=5000)
    return np.percentile(samples[:, 2] - samples[:, 0], [2.5, 97.5])

def training(args, output):
    import tensorflow as tf
    from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, average_precision_score
    tf.config.set_visible_devices([], 'GPU')
    tf.config.experimental.enable_op_determinism()
    sys.path.insert(0, str(args.project))
    from model import build_model

    shutil.copy2(args.project / 'model.py', output / 'model_source.py')
    rows, comparisons, feature_rows = [], [], []
    total = len(DATASETS) * len(MODELS) * len(ORDERS)
    total -= 0 if args.smoke else 6
    run = 0
    for dataset in DATASETS:
        print(f'Loading grouped splits: {dataset}', flush=True)
        manifest, data = read_splits(args.project / 'prepared_corrected_grouped' / dataset, args.smoke)
        (output / f'{dataset}_manifest.json').write_text(json.dumps(manifest, indent=2))
        width = data['train'][0].shape[1]
        with (args.journal / 'feature-order.csv').open(newline='', encoding='utf-8-sig') as file:
            names = sorted(
                (int(row['position_1based']), row['transformed_feature'])
                for row in csv.DictReader(file) if row['dataset'] == dataset
            )
        if [index for index, _ in names] != list(range(1, width + 1)):
            raise ValueError(f'Feature manifest does not match {dataset}.')
        permutations = [np.arange(width)] + [np.random.default_rng(s).permutation(width) for s in ORDER_SEEDS]
        if len({tuple(p) for p in permutations}) != len(ORDERS):
            raise ValueError('Expected three distinct orders.')
        for order, indices in zip(ORDERS, permutations):
            for position, index in enumerate(indices, 1):
                feature_rows.append(dict(dataset=dataset, order=order, position=position,
                                         original_position=int(index + 1), feature=names[index][1]))
        write_rows(output / 'feature-orders.csv', feature_rows)
        y_train, y_val, y_test = (data[split][1] for split in SPLITS)
        sample_weights = np.asarray([manifest['class_weights'][str(int(y))] for y in y_train],
                                    dtype=np.float32)
        train_labels = tf.keras.utils.to_categorical(y_train, 2)
        val_labels = tf.keras.utils.to_categorical(y_val, 2)
        normal, attack = y_test == 0, y_test == 1
        baselines = {}
        for order, indices in zip(ORDERS, permutations):
            x_train, x_val, x_test = (np.ascontiguousarray(data[s][0][:, indices])[..., None]
                                      for s in SPLITS)
            for name in MODELS:
                reused = not args.smoke and order == 'original' and name in MODELS[:3]
                if reused:
                    archive = args.archive
                    folder = archive / f'{dataset}_{name}_seed{SEED}'
                    if json.loads((archive / f'{dataset}_data_manifest.json').read_text()) != manifest:
                        raise ValueError(f'Archived split differs for {folder.name}')
                    with (folder / 'predictions.csv').open(newline='') as file:
                        saved = list(csv.DictReader(file))
                    if not np.array_equal(data['test'][2], [int(r['source_row']) for r in saved]) or not np.array_equal(
                            y_test, [int(r['truth']) for r in saved]):
                        raise ValueError(f'Archived test rows differ for {folder.name}')
                    test = np.array([np.float32(r['attack_probability']) for r in saved], dtype=np.float64)
                    meta = json.loads((folder / 'metrics.json').read_text())
                    parameters, best_epoch = meta['parameters'], meta['best_epoch']
                    with args.thresholds.open(newline='', encoding='utf-8-sig') as file:
                        selected = {float(r['target_validation_FPR_pct']): r for r in csv.DictReader(file)
                                    if (r['dataset'], r['model'], int(r['seed'])) == (dataset, name, SEED)}
                    points = [('fixed_0.5', 0.5, '')]
                    for ceiling in CEILINGS:
                        row = selected[100 * ceiling]
                        threshold = float(row['threshold'])
                        pred = test >= threshold
                        if (np.count_nonzero(normal & pred), np.count_nonzero(attack & ~pred)) != (
                                int(row['test_FP']), int(row['test_FN'])):
                            raise ValueError(f'Archived threshold scores differ for {folder.name}')
                        points.append((f'validation_fpr_{ceiling:g}', threshold, float(row['validation_FPR_pct']) / 100))
                    print(f'Reused original: {folder.name}', flush=True)
                else:
                    run += 1
                    print(f'[{run}/{total}] {dataset} | {name} | {order} | training seed {SEED}', flush=True)
                    tf.keras.backend.clear_session()
                    gc.collect()
                    tf.keras.utils.set_random_seed(SEED)
                    model = architecture(tf, build_model, width, name)
                    folder = output / f'{dataset}_{name}_{order}'
                    folder.mkdir()
                    (folder / 'architecture.json').write_text(model.to_json())
                    checkpoint = str(folder / 'best.weights.h5')
                    model.compile(optimizer=tf.keras.optimizers.Adam(0.001),
                                  loss='categorical_crossentropy', metrics=['accuracy'])
                    history = model.fit(
                        x_train, train_labels, sample_weight=sample_weights,
                        validation_data=(x_val, val_labels), batch_size=1024,
                        epochs=1 if args.smoke else 100, verbose=2,
                        callbacks=[
                            tf.keras.callbacks.ModelCheckpoint(checkpoint, monitor='val_loss', mode='min',
                                                               save_best_only=True, save_weights_only=True),
                            tf.keras.callbacks.EarlyStopping(monitor='val_loss', mode='min', patience=10),
                            tf.keras.callbacks.CSVLogger(str(folder / 'history.csv')),
                        ],
                    )
                    model.load_weights(checkpoint)
                    model.save(str(folder / 'inference.h5'), include_optimizer=False)
                    val = model.predict(x_val, batch_size=1024, verbose=0)[:, 1].astype('float64')
                    test = model.predict(x_test, batch_size=1024, verbose=0)[:, 1].astype('float64')
                    np.savez_compressed(folder / 'test_predictions.npz',
                                        row=data['test'][2], truth=y_test, score=test)
                    parameters = model.count_params()
                    best_epoch = int(np.argmin(history.history['val_loss']) + 1)
                    points = [(point, threshold, float(np.mean(val[y_val == 0] >= threshold)))
                              for point, threshold in [('fixed_0.5', 0.5), *operating_points(val[y_val == 0])]]
                identity = dict(dataset=dataset, model=name, order=order, seed=SEED)
                for point, threshold, validation_fpr in points:
                    predicted = test >= threshold
                    tn, fp, fn, tp = confusion_matrix(y_test, predicted, labels=[0, 1]).ravel()
                    row = dict(**identity, point=point, threshold=threshold,
                               validation_fpr=validation_fpr, origin='archive' if reused else 'new_training',
                               tn=tn, fp=fp, fn=fn, tp=tp, fpr=fp / (fp + tn),
                               attack_recall=tp / (fn + tp),
                               macro_f1=f1_score(y_test, predicted, average='macro'),
                               roc_auc=roc_auc_score(y_test, test),
                               average_precision=average_precision_score(y_test, test),
                               parameters=parameters, best_epoch=best_epoch)
                    rows.append(row)
                    if order == 'original':
                        baselines[name, point] = (predicted, row)
                        continue
                    reference, base = baselines[name, point]
                    rng = np.random.default_rng(2718)
                    fp_ci = paired_interval(reference[normal], predicted[normal], rng)
                    fn_ci = paired_interval(~reference[attack], ~predicted[attack], rng)
                    comparisons.append(dict(**identity, point=point,
                        delta_macro_f1=row['macro_f1']-base['macro_f1'],
                        delta_fp=fp-base['fp'], fp_ci_low=fp_ci[0], fp_ci_high=fp_ci[1],
                        delta_fn=fn-base['fn'], fn_ci_low=fn_ci[0], fn_ci_high=fn_ci[1]))
                write_rows(output / 'results.csv', rows)
                if comparisons:
                    write_rows(output / 'paired-vs-original.csv', comparisons)
                if not reused:
                    print(f'[{run}/{total}] Saved: {folder.name}', flush=True)

def canonical_category(value):
    import pandas as pd

    if pd.isna(value):
        return '<missing>'
    s = str(value).strip()
    if s.lower() in ['', '-', 'nan', 'none', 'null', 'na']:
        return '<missing>'
    if re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?', s):
        d = Decimal(s)
        return '0' if d == 0 else format(d.normalize(), 'f')
    return s

def worker(args):
    import numpy as np
    import psutil
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    proc = psutil.Process()
    meta = json.loads((args.worker/'metrics.json').read_text())
    with np.load(args.data_dir/meta['dataset']/'test.npz') as z:
        x = z['X'][:max(args.samples,args.batch_size), :, None].copy()
        source_rows = z['source_row'][:len(x)].copy()
    proc.cpu_percent(interval=.25)
    host_load = psutil.cpu_percent(interval=.25)
    frequency = psutil.cpu_freq()
    baseline = proc.memory_info().rss
    model = tf.keras.models.load_model(str(args.worker/'inference.h5'),compile=False)
    loaded = proc.memory_info().rss
    @tf.function
    def infer(a):
        return model(a, training=False)
    single = tf.convert_to_tensor(x[:1]); batch = tf.convert_to_tensor(x[:args.batch_size])
    for _ in range(10): infer(single).numpy(); infer(batch).numpy()
    peak = [proc.memory_info().rss]; stop = threading.Event()
    def monitor():
        while not stop.wait(.005): peak[0] = max(peak[0],proc.memory_info().rss)
    t = threading.Thread(target=monitor,daemon=True);t.start()
    latencies=[]; cpu0=proc.cpu_times(); start=time.perf_counter()
    for i in range(args.samples):
        sample=tf.convert_to_tensor(x[i%len(x):i%len(x)+1])
        tick=time.perf_counter();infer(sample).numpy();latencies.append((time.perf_counter()-tick)*1000)
    elapsed=time.perf_counter()-start; cpu1=proc.cpu_times()
    times=[]
    for _ in range(20):
        tick=time.perf_counter();infer(batch).numpy();times.append(time.perf_counter()-tick)
    stop.set();t.join();peak[0]=max(peak[0],proc.memory_info().rss)
    cpu_seconds=(cpu1.user+cpu1.system)-(cpu0.user+cpu0.system)

    import pandas as pd
    import joblib
    manifest=json.loads((args.data_dir/meta['dataset']/'manifest.json').read_text())
    pipeline=joblib.load(args.data_dir/meta['dataset']/'preprocessor.joblib')
    raw=pd.read_csv(manifest['source'],low_memory=False).iloc[source_rows].copy()
    raw.columns=raw.columns.str.strip()
    numeric=pipeline[0].transformers_[0][2];cats=pipeline[0].transformers_[1][2]
    def preprocess(frame):
        frame=frame.copy()
        for c in numeric:
            v=frame[c].astype('string').str.strip()
            missing=v.isna()|v.str.lower().isin(['','-','nan','null','none','na'])
            hexadecimal=v.str.match(r'^0[xX][0-9a-fA-F]+$',na=False)
            v.loc[hexadecimal]=v.loc[hexadecimal].map(lambda s:str(int(s,16)))
            frame[c]=pd.to_numeric(v.mask(missing),errors='coerce').astype(float).replace([np.inf,-np.inf],np.nan)
        for c in cats:
            if manifest.get('preprocessing_version',2)>=3:
                frame[c]=frame[c].map(canonical_category)
            else:
                frame[c]=frame[c].astype('string').str.strip().fillna('<missing>').astype(str)
        return pipeline.transform(frame).astype(np.float32)[...,None]
    assert np.array_equal(preprocess(raw),x)
    pre_times=[];end_times=[]
    for i in range(min(args.samples,30)):
        frame=raw.iloc[i%len(raw):i%len(raw)+1]
        tick=time.perf_counter();prepared=preprocess(frame);pre_times.append((time.perf_counter()-tick)*1000)
        tick=time.perf_counter();prepared=preprocess(frame);infer(tf.convert_to_tensor(prepared)).numpy()
        end_times.append((time.perf_counter()-tick)*1000)
    steps=x.shape[1]; channels=1;macs=0
    for layer in model.layers:
        k=layer.__class__.__name__
        if k=='Conv1D':
            macs+=steps*layer.filters*layer.kernel_size[0]*channels;channels=layer.filters
        elif k=='MaxPooling1D':steps=(steps+layer.strides[0]-1)//layer.strides[0]
        elif k in ['GRU','LSTM']:
            gates=3 if k=='GRU' else 4
            macs+=steps*gates*(channels*layer.units+layer.units**2);channels=layer.units
        elif k=='Flatten':channels*=steps;steps=1
        elif k=='Dense':macs+=channels*layer.units;channels=layer.units
    result=dict(meta,latency_median_ms=float(np.median(latencies)),
        latency_p95_ms=float(np.percentile(latencies,95)),single_throughput_samples_s=args.samples/elapsed,
        batch_throughput_samples_s=len(batch)/float(np.median(times)),benchmark_batch=len(batch),
        benchmark_samples=args.samples,cpu_percent_one_core=cpu_seconds/elapsed*100,
        cpu_percent_machine=cpu_seconds/elapsed*100/(psutil.cpu_count() or 1),
        baseline_RSS_MB=baseline/2**20,loaded_RSS_MB=loaded/2**20,peak_inference_RSS_MB=peak[0]/2**20,
        load_RSS_delta_MB=(loaded-baseline)/2**20,weights_bytes=sum(w.nbytes for w in model.get_weights()),
        trainable_parameters=sum(int(np.prod(w.shape)) for w in model.trainable_weights),
        nontrainable_parameters=sum(int(np.prod(w.shape)) for w in model.non_trainable_weights),
        affine_MACs=int(macs),affine_FLOPs=int(2*macs),cpu_threads=args.threads)
    result.update(preprocessing_median_ms=float(np.median(pre_times)),
        preprocessing_p95_ms=float(np.percentile(pre_times,95)),
        end_to_end_median_ms=float(np.median(end_times)),end_to_end_p95_ms=float(np.percentile(end_times,95)))

    result.update(peak_RSS_delta_MB=(peak[0]-baseline)/2**20,
                  host_load_before_percent=host_load,
                  cpu_frequency_before_mhz=frequency.current if frequency else None)
    args.worker_output.write_text(json.dumps(result, indent=2))

def profiling(args, output):
    rows = []
    sources = [args.archive]
    checkpoints = []
    for dataset in DATASETS:
        for name in MODELS[:3]:
            for seed in (7, 42, 123, 2024):
                label = f'{dataset}_{name}_seed{seed}'
                folder = next((p / label for p in sources if (p / label / 'inference.h5').is_file()), None)
                if folder is None:
                    raise FileNotFoundError(label)
                checkpoints.append(folder)
    if args.smoke:
        checkpoints = checkpoints[:1]
    repetitions = 1 if args.smoke else 3
    (output / 'settings.json').write_text(json.dumps(dict(repetitions=repetitions, threads=1,
        samples=100, batch_size=32, launch_order='alternated by repetition', smoke=args.smoke), indent=2))
    total = len(checkpoints) * repetitions
    for repetition in range(1, repetitions + 1):
        order = checkpoints if repetition % 2 else list(reversed(checkpoints))
        for folder in order:
            result_file = output / f'{folder.name}_repeat{repetition}.json'
            print(f'[{len(rows)+1}/{total}] CPU profile | {folder.name} | repeat {repetition}', flush=True)
            subprocess.run([sys.executable, '-B', '-u', __file__, '--project', str(args.project),
                            '--worker', str(folder), '--worker-output', str(result_file)], check=True)
            row = json.loads(result_file.read_text())
            rows.append(dict(repetition=repetition, **row))
            write_rows(output / 'cpu_repeated_processes.csv', rows)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--worker-output', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--thresholds', type=Path)
    args = parser.parse_args()
    args.project = args.project.resolve()
    args.archive = (args.archive or args.project / 'results_matched').resolve()
    args.thresholds = args.thresholds or args.project / 'validation-thresholds.csv'
    if args.worker:
        worker(SimpleNamespace(worker=args.worker, worker_output=args.worker_output,
                               data_dir=args.project / 'prepared_corrected_grouped',
                               threads=1, samples=100, batch_size=32))
        return
    args.journal = Path(__file__).resolve().parent / 'evidence'
    output_root = args.output_root or args.project / 'outputs'
    output_root.mkdir(parents=True, exist_ok=True)
    kind = 'Smoke' if args.smoke else 'Runs'
    output = output_root / (('IJIES_CPU_Profile_' if args.profile else 'IJIES_Feature_Order_Reuse_') + kind + '_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir()
    settings = dict(training_seed=SEED, permutation_seeds=ORDER_SEEDS, models=MODELS, orders=ORDERS,
                    device='CPU', epochs=1 if args.smoke else 100, patience=10, batch_size=1024,
                    validation_fpr_ceilings=CEILINGS, smoke=args.smoke)
    (output / 'settings.json').write_text(json.dumps(settings, indent=2))
    shutil.copy2(__file__, output / 'runner_source.py')
    print(f'Results folder: {output}', flush=True)
    if args.profile:
        profiling(args, output)
    else:
        training(args, output)
    print(f'Completed: {output}', flush=True)

if __name__ == '__main__':
    main()
