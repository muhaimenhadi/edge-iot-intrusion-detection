from importlib.util import module_from_spec, spec_from_file_location
import argparse
import csv
import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ.setdefault('TF_DETERMINISTIC_OPS', '1')
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

FEATURES = ['duration', 'forward_packets', 'backward_packets', 'protocol_tcp', 'protocol_udp', 'protocol_icmp']
TON_FIELDS = ['duration', 'src_pkts', 'dst_pkts']
RT_FIELDS = ['flow_duration', 'fwd_pkts_tot', 'bwd_pkts_tot']
BENIGN = {'MQTT_Publish', 'Thing_Speak', 'Wipro_bulb'}
ATTACK = {'ARP_poisioning', 'DDOS_Slowloris', 'DOS_SYN_Hping', 'Metasploit_Brute_Force_SSH',
          'NMAP_FIN_SCAN', 'NMAP_OS_DETECTION', 'NMAP_TCP_scan', 'NMAP_UDP_SCAN', 'NMAP_XMAS_TREE_SCAN'}
RUNS = list(itertools.product(['cnn_gru', 'cnn_lstm', 'cnn'], [7, 42, 123, 2024]))
BUDGETS = (.001, .01, .05)

def inputs(data, fields):
    numeric = data[fields].to_numpy(dtype=np.float64)
    protocol = data['proto'].str.strip().str.lower().to_numpy()
    assert np.isfinite(numeric).all() and (numeric >= 0).all()
    assert set(protocol) <= {'tcp', 'udp', 'icmp'}
    matrix = np.column_stack([numeric, *(protocol == v for v in ('tcp', 'udp', 'icmp'))])
    matrix[matrix == 0] = 0.0
    return matrix

def matrix_for_model(raw, scaler):
    return np.column_stack([scaler.transform(raw[:, :3]), raw[:, 3:]]).astype(np.float32)[..., None]

def threshold(probabilities, labels, ceiling):
    scores = np.sort(probabilities[labels == 0])[::-1]
    return float(np.nextafter(scores[int(np.floor(ceiling * len(scores)))], np.inf))

def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('project', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--smoke', action='store_true')
    a = parser.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(a.project))
    spec = spec_from_file_location('build_variant_source', Path(__file__).with_name('train-original.py'))
    source = module_from_spec(spec)
    spec.loader.exec_module(source)
    build_variant = source.build_variant
    tf.config.set_visible_devices([], 'GPU')
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()

    source = a.project / 'train_test_network.csv'
    data = pd.read_csv(source, usecols=TON_FIELDS + ['proto', 'label'])
    x, y = inputs(data, TON_FIELDS), data['label'].to_numpy(dtype=np.int64)
    assert set(y) == {0, 1}
    _, groups = np.unique(x, axis=0, return_inverse=True)
    train, val = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=31415).split(x, y, groups))
    if a.smoke:
        train = np.concatenate([train[y[train] == label][:2048] for label in (0, 1)])
        val = np.concatenate([val[y[val] == label][:1024] for label in (0, 1)])
    assert not set(groups[train]) & set(groups[val])
    scaler = StandardScaler().fit(x[train, :3])
    xt, xv = matrix_for_model(x[train], scaler), matrix_for_model(x[val], scaler)

    seen = {row.tobytes() for row in xt}
    keep = np.array([row.tobytes() not in seen for row in xv])
    xv, val = xv[keep], val[keep]
    assert set(y[val]) == {0, 1}
    np.savez_compressed(a.output/'source_split.npz',train_rows=train,validation_rows=val)
    weights = compute_class_weight('balanced', classes=np.array([0,1]), y=y[train])
    config = dict(features=FEATURES,seeds=[7,42,123,2024],group_split_seed=31415,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        train_size=len(train),validation_size=len(val),validation_float32_overlap_excluded=int((~keep).sum()),
        class_weights=weights.tolist(),scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist(),
        optimizer='Adam',learning_rate=.001,batch_size=1024,max_epochs=100,patience=10,
        operating_points=[.5,*BUDGETS],smoke=a.smoke,
        train_class_counts=np.bincount(y[train]).tolist(),validation_class_counts=np.bincount(y[val]).tolist())
    (a.output/'protocol.json').write_text(json.dumps(config,indent=2))
    recipes = RUNS[:1] if a.smoke else RUNS
    frozen = []
    for variant, seed in recipes:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        net = build_variant(len(FEATURES), variant)
        net.compile(optimizer=tf.keras.optimizers.Adam(.001),loss='sparse_categorical_crossentropy')
        run = a.output/f'{variant}_{seed}'
        run.mkdir()
        weights_file = run/'best.weights.h5'
        history = net.fit(xt,y[train],sample_weight=weights[y[train]],validation_data=(xv,y[val]),batch_size=1024,
            epochs=1 if a.smoke else 100,verbose=0,callbacks=[
                tf.keras.callbacks.ModelCheckpoint(str(weights_file),monitor='val_loss',save_best_only=True,save_weights_only=True),
                tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=10),
                tf.keras.callbacks.CSVLogger(str(run/'history.csv'))])
        net.load_weights(str(weights_file))
        scores = net.predict(xv,batch_size=1024,verbose=0)[:,1].astype(np.float64)
        frozen.append(dict(model=variant,seed=seed,params=net.count_params(),
            best_epoch=int(np.argmin(history.history['val_loss']))+1,
            thresholds={'fixed_0.5':.5,**{f'validation_fpr_{rate:g}':threshold(scores,y[val],rate) for rate in BUDGETS}}))
        print('Fitted',variant,seed,'best epoch',frozen[-1]['best_epoch'],flush=True)
    (a.output/'frozen-thresholds.json').write_text(json.dumps(frozen,indent=2))
    if a.smoke:
        print('Smoke test passed without external scoring',flush=True)
        return
    external_file = a.project/'RT_IOT2022'
    data = pd.read_csv(external_file,usecols=RT_FIELDS+['proto','Attack_type'])
    assert set(data.Attack_type) == BENIGN | ATTACK
    external = inputs(data,RT_FIELDS)
    labels = (~data.Attack_type.isin(BENIGN)).to_numpy(dtype=int)
    external_x = matrix_for_model(external,scaler)
    source_values = {row.tobytes() for row in x[train]}
    seen_at_source = np.array([row.tobytes() in source_values for row in external])
    rows = []
    for spec in frozen:
        v,s = spec['model'],spec['seed']
        tf.keras.backend.clear_session()
        model = build_variant(len(FEATURES),v)
        model.load_weights(str(a.output/f'{v}_{s}'/'best.weights.h5'))
        scores = model.predict(external_x,batch_size=1024,verbose=0)[:,1].astype(np.float64)
        for group, mask in [('all',np.ones(len(labels),dtype=bool)),('matched_input',seen_at_source),('unseen_input',~seen_at_source)]:
            yy,pp = labels[mask],scores[mask]
            assert set(yy)=={0,1}
            auc, ap = roc_auc_score(yy,pp), average_precision_score(yy,pp)
            for point,t in spec['thresholds'].items():
                tn,fp,fn,tp = confusion_matrix(yy,pp>=t,labels=[0,1]).ravel()
                rows.append(dict(model=v,seed=s,cohort=group,operating_point=point,threshold=t,
                    TN=tn,FP=fp,FN=fn,TP=tp,FPR=fp/(fp+tn),recall=tp/(tp+fn),roc_auc=auc,average_precision=ap))
    write_csv(a.output/'external-results.csv',rows)
    results=pd.DataFrame(rows)
    results.groupby(['model','cohort','operating_point'])[['FP','FN','FPR','recall','roc_auc','average_precision']].agg(['mean','std']).to_csv(a.output/'external-summary.csv')
    print('Completed external evaluation',len(rows),'operating-point records',flush=True)

if __name__=='__main__':
    main()
