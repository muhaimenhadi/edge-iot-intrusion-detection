import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
from pathlib import Path
import argparse,csv,math
import numpy as np
import tensorflow as tf

def threshold_for_budget(scores, labels, rate):
    benign = np.sort(scores[labels == 0])[::-1]
    allowed = math.floor(rate * len(benign))
    return np.nextafter(benign[allowed], np.inf)

def confusion(scores, labels, threshold):
    calls = scores >= threshold
    benign = labels == 0
    attacks = labels == 1
    return int(np.sum(calls & benign)), int(np.sum(~calls & attacks))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('project', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = args.project
    runs = [root / 'results_matched']
    tf.config.set_visible_devices([], 'GPU')
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    rows = []
    for dataset in ('ton_iot','edge_iiot'):
        folder = root / 'prepared_corrected_grouped' / dataset
        with np.load(folder / 'validation.npz') as z:
            x_val, y_val = z['X'][...,None], z['y']
        with np.load(folder / 'test.npz') as z:
            test_ids, test_labels = z['source_row'], z['y']
        for model in ('cnn_gru','cnn_lstm','cnn'):
            for seed in (7,42,123,2024):
                run = f'{dataset}_{model}_seed{seed}'
                directory, = [base / run for base in runs if (base / run / 'inference.h5').is_file()]
                with (directory/'predictions.csv').open(newline='') as handle:
                    test = list(csv.DictReader(handle))
                y_test = np.array([int(r['truth']) for r in test])
                assert np.array_equal(test_labels, y_test)
                assert np.array_equal(test_ids, [int(r['source_row']) for r in test])
                scores = np.array([np.float32(r['attack_probability']) for r in test],dtype=np.float64)
                fixed = confusion(scores, y_test, .5)
                pred = np.array([int(r['prediction']) for r in test])
                assert fixed == (int(np.sum((y_test == 0)&(pred == 1))),
                                 int(np.sum((y_test == 1)&(pred == 0))))
                network = tf.keras.models.load_model(directory/'inference.h5',compile=False)
                val = network.predict(x_val,batch_size=1024,verbose=0)[:,1].astype(np.float64)
                assert np.all(np.isfinite(val)) and np.all(np.isfinite(scores))
                for budget in (.001,.01,.05):
                    threshold = threshold_for_budget(val,y_val,budget)
                    vfp,vfn = confusion(val,y_val,threshold)
                    fp,fn = confusion(scores,y_test,threshold)
                    vn = int(np.sum(y_val==0))
                    tn,ta = int(np.sum(y_test==0)),int(np.sum(y_test==1))
                    assert vfp <= math.floor(budget*vn)
                    rows.append(dict(dataset=dataset,model=model,seed=seed,target_validation_FPR_pct=100*budget,
                        threshold=repr(float(threshold)),validation_normal=vn,validation_FP=vfp,validation_FN=vfn,
                        validation_FPR_pct=100*vfp/vn,test_normal=tn,test_attack=ta,test_FP=fp,test_FN=fn,
                        test_FPR_pct=100*fp/tn,test_attack_recall_pct=100*(ta-fn)/ta))
                tf.keras.backend.clear_session()
                print('Completed',run,flush=True)
    assert len(rows)==72
    with args.output.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

if __name__=='__main__':
    main()
