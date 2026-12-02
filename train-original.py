import os
os.environ.setdefault('TF_DETERMINISTIC_OPS', '1')
import argparse
import gc
import json
import time
import platform
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import psutil
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                             average_precision_score, matthews_corrcoef)
from model import build_model

class EpochResources(tf.keras.callbacks.Callback):

    def on_epoch_begin(self,epoch,logs=None):
        self.started=time.perf_counter()
        self.process=psutil.Process()
        self.cpu_start=self.process.cpu_times()
        self.rss=self.process.memory_info().rss
    def on_train_batch_end(self,batch,logs=None):
        self.rss=max(self.rss,self.process.memory_info().rss)
    def on_epoch_end(self,epoch,logs=None):
        elapsed=time.perf_counter()-self.started
        cpu=self.process.cpu_times()
        logs['epoch_time_s']=elapsed
        logs['epoch_observed_RSS_MB']=self.rss/2**20
        logs['epoch_cpu_percent_one_core']=100*((cpu.user+cpu.system)-(self.cpu_start.user+self.cpu_start.system))/elapsed

def build_variant(features, variant):
    original = build_model(features)
    if variant == 'full':
        return original
    remove = {'cnn_gru': {'LSTM'}, 'cnn_lstm': {'GRU'}, 'cnn': {'GRU', 'LSTM'}}[variant]

    layers = [layer.__class__.from_config(layer.get_config()) for layer in original.layers
              if layer.__class__.__name__ not in remove]
    result = tf.keras.Sequential(layers)
    result.build((None, features, 1))
    return result

def run(args):
    devices = tf.config.list_physical_devices('GPU')
    if not devices and not args.cpu:
        raise RuntimeError('No GPU detected. Activate edge-iot or explicitly select --cpu.')
    if args.cpu:
        tf.config.set_visible_devices([], 'GPU')
    else:
        for gpu in devices:
            tf.config.experimental.set_memory_growth(gpu, True)
    tf.config.experimental.enable_op_determinism()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir/'config.json').write_text(json.dumps(vars(args), default=str, indent=2))
    shutil.copy2(Path(__file__).with_name('model.py'),args.output_dir/'model_source.py')
    shutil.copy2(Path(__file__),args.output_dir/'runner_source.py')
    rows = []
    for dataset in args.datasets:
        folder = args.data_dir/dataset
        manifest = json.loads((folder/'manifest.json').read_text())
        if manifest.get('preprocessing_version') != 3:
            raise ValueError('This runner requires corrected version-3 data')
        (args.output_dir/(dataset+'_data_manifest.json')).write_text(json.dumps(manifest,indent=2))
        data = {}
        for split in ['train', 'validation', 'test']:
            with np.load(folder/(split+'.npz')) as f:
                data[split] = (f['X'][..., None], f['y'], f['source_row'])
        if args.smoke:
            for split, (x,y,ids) in data.items():

                take = np.concatenate([np.flatnonzero(y==c)[:16] for c in [0,1]])
                data[split] = (x[take], y[take], ids[take])
        for variant in args.variants:
            seeds = ([42] if args.smoke else args.seeds) if variant in ['full','cnn_gru'] else [42]
            for seed in seeds:
                tf.keras.backend.clear_session(); gc.collect()
                tf.keras.utils.set_random_seed(seed)
                out = args.output_dir/('%s_%s_seed%d' % (dataset,variant,seed))
                out.mkdir()
                model = build_variant(data['train'][0].shape[1], variant)
                (out/'architecture.json').write_text(model.to_json())
                model.compile(optimizer=tf.keras.optimizers.Adam(.001),
                              loss='categorical_crossentropy',metrics=['accuracy'])
                weights = {int(k):v for k,v in manifest['class_weights'].items()}

                train_targets = tf.keras.utils.to_categorical(data['train'][1], num_classes=2)
                val_targets = tf.keras.utils.to_categorical(data['validation'][1], num_classes=2)
                sample_weights = np.asarray([weights[int(y)] for y in data['train'][1]], dtype=np.float32)
                start = time.perf_counter()
                history = model.fit(data['train'][0],train_targets,
                    validation_data=(data['validation'][0], val_targets), sample_weight=sample_weights,
                    epochs=1 if args.smoke else args.epochs,batch_size=args.batch_size,
                    callbacks=[tf.keras.callbacks.ModelCheckpoint(str(out/'best.weights.h5'),
                               monitor='val_loss',save_best_only=True,save_weights_only=True),
                               tf.keras.callbacks.EarlyStopping(monitor='val_loss', mode='min', patience=args.patience, min_delta=0.0, restore_best_weights=True, verbose=1),
                               EpochResources(),
                               tf.keras.callbacks.CSVLogger(str(out/'history.csv'))],verbose=1)
                elapsed = time.perf_counter()-start
                model.load_weights(str(out/'best.weights.h5'))

                model.save(str(out/'inference.h5'),include_optimizer=False)
                prob = model.predict(data['test'][0],batch_size=args.batch_size,verbose=0)[:,1]
                y = data['test'][1]; pred = (prob>=.5).astype(int)
                cm = confusion_matrix(y,pred,labels=[0,1]); tn,fp,fn,tp=cm.ravel()
                report = classification_report(y,pred,labels=[0,1],
                    target_names=['normal','attack'],output_dict=True,zero_division=0)
                pd.DataFrame(report).T.to_csv(out/'classification.csv')
                pd.DataFrame(cm,index=['true_normal','true_attack'],
                             columns=['pred_normal','pred_attack']).to_csv(out/'confusion.csv')
                pd.DataFrame(dict(source_row=data['test'][2],truth=y,prediction=pred,
                                  attack_probability=prob)).to_csv(out/'predictions.csv',index=False)
                row=dict(dataset=dataset,variant=variant,seed=seed,
                    accuracy=report['accuracy'],macro_f1=report['macro avg']['f1-score'],
                    attack_f1=report['attack']['f1-score'],attack_recall=report['attack']['recall'],
                    attack_precision=report['attack']['precision'],fpr=float(fp/(fp+tn)),
                    fnr=float(fn/(fn+tp)),roc_auc=roc_auc_score(y,prob),
                    average_precision=average_precision_score(y,prob),mcc=matthews_corrcoef(y,pred),
                    parameters=model.count_params(),inference_file_bytes=(out/'inference.h5').stat().st_size,
                    epochs_completed=len(history.history['loss']),early_stopping_patience=args.patience,
                    training_seconds=elapsed,best_epoch=int(np.argmin(history.history['val_loss'])+1),
                    tensorflow=tf.__version__,python=platform.python_version(),
                    smoke_test=args.smoke,device='CPU' if args.cpu else str(devices))
                (out/'metrics.json').write_text(json.dumps(row,indent=2))
                rows.append(row)
                results=pd.DataFrame(rows); results.to_csv(args.output_dir/'all_runs.csv',index=False)
                metrics=['accuracy','macro_f1','attack_f1','attack_recall','attack_precision',
                         'fpr','fnr','roc_auc','average_precision','mcc','training_seconds']
                results.groupby(['dataset','variant'])[metrics].agg(['mean','std','count']).to_csv(
                    args.output_dir/'seed_summary.csv')
                results[results.seed==42].to_csv(args.output_dir/'ablation_seed42.csv',index=False)
                print('Completed:',dataset,variant,seed,flush=True)
    print('SMOKE TEST ONLY' if args.smoke else 'Experiments completed',args.output_dir)
    if not args.smoke:
        subprocess.run([sys.executable,str(Path(__file__).with_name('collect-results.py')),
            '--results-dir',str(args.output_dir),'--data-dir',str(args.data_dir),
            '--output',str(args.output_dir/'Research_Results.xlsx')],check=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data-dir',type=Path,default=Path('prepared_corrected_grouped'))
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--datasets',nargs='+',choices=['ton_iot','edge_iiot'],default=['ton_iot','edge_iiot'])
    p.add_argument('--variants',nargs='+',choices=['full','cnn_gru','cnn_lstm','cnn'],
                   default=['cnn_gru'])
    p.add_argument('--seeds',nargs='+',type=int,default=[42,123,2024,7])
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--patience',type=int,default=10)
    p.add_argument('--batch-size',type=int,default=1024)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--cpu',action='store_true')
    p.set_defaults(cpu=True)
    args=p.parse_args()
    if args.epochs<1 or args.batch_size<1 or args.patience<1: p.error('Epochs and batch size must be positive')
    run(args)
