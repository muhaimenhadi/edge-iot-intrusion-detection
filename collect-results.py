from importlib.util import module_from_spec, spec_from_file_location
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import argparse
import json
import subprocess
import sys
import time
import threading
from pathlib import Path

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
    spec = spec_from_file_location('canonical_category_source', Path(__file__).with_name('prepare-data.py'))
    source = module_from_spec(spec)
    spec.loader.exec_module(source)
    canonical_category = source.canonical_category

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

    model.compile(optimizer='adam',loss='categorical_crossentropy',metrics=['accuracy'])
    for split in ['train','test']:
        with np.load(args.data_dir/meta['dataset']/(split+'.npz')) as z:
            xx=z['X'][...,None];yy=tf.keras.utils.to_categorical(z['y'],2)
        tick=time.perf_counter()
        loss,accuracy=model.evaluate(xx,yy,batch_size=args.batch_size,verbose=0)
        result[split+'_evaluation_seconds']=time.perf_counter()-tick
        result[split+'_best_checkpoint_loss']=float(loss)
        result[split+'_best_checkpoint_accuracy']=float(accuracy)
        del xx,yy

    try:
        from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
        from tensorflow.python.framework import ops
        layers=[]
        for layer in model.layers:
            cfg=layer.get_config()
            if layer.__class__.__name__ in ['GRU','LSTM']:cfg['unroll']=True
            layers.append(layer.__class__.from_config(cfg))
        clone=tf.keras.Sequential(layers);clone.build((None,x.shape[1],1));clone.set_weights(model.get_weights())
        assert np.allclose(clone(single,training=False).numpy(),model(single,training=False).numpy(),rtol=1e-4,atol=1e-6)
        @tf.function
        def graph_call(a):return clone(a,training=False)
        frozen=convert_variables_to_constants_v2(graph_call.get_concrete_function(tf.TensorSpec([1,x.shape[1],1],tf.float32)))
        graph=frozen.graph;options=tf.compat.v1.profiler.ProfileOptionBuilder.float_operation();options['output']='none'
        stat=tf.compat.v1.profiler.profile(graph=graph,options=options)
        compute_types={'Conv2D','MatMul','BatchMatMulV2','BiasAdd','Add','AddV2','Sub','Mul','Div','RealDiv','Sigmoid','Tanh','Softmax','LeakyRelu','MaxPool','MaxPoolV2'}
        missing=set()
        for op in graph.get_operations():
            if op.type in compute_types:
                try:
                    value=ops.get_stats_for_node_def(graph,op.node_def,'flops').value
                    if value is None:missing.add(op.type)
                except Exception:missing.add(op.type)
        loops=any(op.type in ['While','StatelessWhile'] for op in graph.get_operations())
        result.update(profiler_FLOPs=int(stat.total_float_ops),profiler_MFLOPs=float(stat.total_float_ops)/1e6,
            profiler_input='[1, %d, 1]'%x.shape[1],profiler_unrolled=True,
            profiler_unregistered_compute_ops=','.join(sorted(missing)),
            profiler_status='partial operator coverage' if missing or loops else 'registered graph operation count; convention-specific')
    except Exception as exc:
        result.update(profiler_FLOPs=None,profiler_status='unavailable: '+str(exc))
    result['affine_MFLOPs']=result['affine_FLOPs']/1e6
    args.worker_output.write_text(json.dumps(result,indent=2))

def collect(args):
    import pandas as pd
    import numpy as np
    import platform
    import psutil
    import openpyxl
    from openpyxl.styles import Font, PatternFill
    if args.wait_complete:
        wait_started=time.monotonic()
        cfg=json.loads((args.results_dir/'config.json').read_text())
        expected=len(cfg['datasets'])*sum(len(cfg.get('seeds',[42,123,2024,7])) if v in ['full','cnn_gru'] else 1 for v in cfg['variants'])
        while len(list(args.results_dir.glob('*/metrics.json')))<expected:
            if time.monotonic()-wait_started>172800:
                raise TimeoutError('Training not complete within 48 hours; collection stopped without changing training')
            print('Waiting for training: %d/%d completed'%(len(list(args.results_dir.glob('*/metrics.json'))),expected),flush=True)
            time.sleep(10)
    runs=sorted(args.results_dir.glob('*/metrics.json'))
    if not runs:raise ValueError('No completed runs found')
    if args.limit:runs=runs[:args.limit]
    if args.output.exists():raise FileExistsError('Choose a new Excel filename; existing output protected')
    cache=args.output.parent/(args.output.stem+'_measurements');cache.mkdir(parents=True,exist_ok=False)
    rows=[];history=[];classifications=[];confusions=[];settings=[]
    for i,path in enumerate(runs,1):
        print('Benchmark %d/%d: %s'%(i,len(runs),path.parent.name),flush=True)
        dest=cache/(path.parent.name+'.json')
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',str(path.parent),
            '--worker-output',str(dest),'--data-dir',str(args.data_dir),
            '--threads',str(args.threads),'--samples',str(args.samples),'--batch-size',str(args.batch_size)],check=True)
        row=json.loads(dest.read_text());rows.append(row)
        keys={k:row[k] for k in ['dataset','variant','seed']}
        for filename,collection in [('history.csv',history),('classification.csv',classifications),('confusion.csv',confusions)]:
            frame=pd.read_csv(path.parent/filename)
            if filename=='history.csv':
                frame.insert(0,'Epoch',frame.pop('epoch').astype(int)+1 if 'epoch' in frame else np.arange(1,len(frame)+1))
            for k,v in reversed(list(keys.items())):frame.insert(0,k,v)
            collection.append(frame)
        hist=history[-1]
        settings.append(dict(keys,epoch_count=len(hist),best_epoch_val_loss=int(hist.loc[hist.val_loss.idxmin(),'Epoch']),
            best_epoch_val_accuracy=int(hist.loc[hist.val_accuracy.idxmax(),'Epoch']),
            final_train_accuracy=float(hist.accuracy.iloc[-1]),final_val_accuracy=float(hist.val_accuracy.iloc[-1]),
            final_train_loss=float(hist.loss.iloc[-1]),final_val_loss=float(hist.val_loss.iloc[-1]),
            best_train_accuracy=float(hist.accuracy.max()),best_val_accuracy=float(hist.val_accuracy.max()),
            min_train_loss=float(hist.loss.min()),min_val_loss=float(hist.val_loss.min())))
    allruns=pd.DataFrame(rows);keys=['dataset','variant','seed']
    full=allruns[allruns.variant.isin(['full','cnn_gru'])]
    metrics=['accuracy','macro_f1','attack_f1','attack_recall','attack_precision','fpr','fnr','roc_auc',
        'average_precision','mcc','training_seconds','latency_median_ms','latency_p95_ms',
        'peak_inference_RSS_MB','batch_throughput_samples_s']
    summary=full.groupby(['dataset','variant'])[metrics].agg(['mean','std','count']);summary.columns=['_'.join(c) for c in summary.columns]
    protocol=pd.DataFrame([
        ('Device','CPU only; fresh subprocess per saved model'),('CPU',platform.processor()),
        ('Logical CPUs',psutil.cpu_count()),('RAM bytes',psutil.virtual_memory().total),
        ('Threads',args.threads),('Single sample calls',args.samples),('Warmup','10 calls per shape'),
        ('Latency','Batch=1; tensor created before timing; synchronous numpy conversion; preprocessing excluded'),
        ('Throughput','20 batch calls; median; preprocessing excluded'),
        ('RAM','Whole process RSS includes TensorFlow and loaded data; sampled every 5ms; not model-only memory'),
        ('CPU percent','Measured over single-sample loop; one-core and whole-machine normalization both reported'),
        ('Affine MACs/FLOPs','Conv/Dense/GRU/LSTM affine work at all steps; FLOPs=2*MACs; excludes bias, gates, activations, pooling'),
        ('Training history','All saved epochs; accuracy/loss are fit logs, not reevaluation of best model'),
        ('Epoch timing','epoch_time_s and epoch_observed_RSS_MB retained when recorded by new runner; batch-boundary RSS is not continuous peak; missing values are not invented'),
        ('Preprocessing','Up to 30 single-row calls: schema conversion + saved pipeline; includes Python/pandas overhead; excludes CSV I/O and network feature extraction'),
        ('Missing measurements','Energy is not measured; full graph FLOPs are not claimed'),
        ('Profiler FLOPs','Batch=1, frozen inference graph; recurrent clone unrolled with identical weights; count registered ops only; see per-run coverage status'),
        ('Checkpoint loss','Unweighted train/test categorical crossentropy at best validation-loss weights; distinct from class-weighted training loss'),
        ('Smoke','Partial report' if args.limit else 'All completed runs; compare count against your selected experiment plan')
    ],columns=['Item','Value'])
    with pd.ExcelWriter(args.output,engine='openpyxl') as writer:
        for sheet,frame in [('Summary',summary.reset_index()),('All_Runs',allruns),
            ('Ablation',allruns[allruns.seed==42]),('Epoch_History',pd.concat(history,ignore_index=True)),
            ('Epoch_Summary',pd.DataFrame(settings)),('Classification_Reports',pd.concat(classifications,ignore_index=True)),
            ('Confusion_Matrix',pd.concat(confusions,ignore_index=True)),
            ('Model_Complexity',allruns[keys+['parameters','trainable_parameters','nontrainable_parameters',
                'weights_bytes','inference_file_bytes','affine_MACs','affine_FLOPs','affine_MFLOPs',
                'profiler_FLOPs','profiler_status']]),
            ('Runtime_Resources',allruns[keys+[c for c in allruns if any(t in c for t in ['latency','throughput','RSS','cpu_percent','preprocessing','end_to_end'])]]),
            ('Run_Info',protocol)]:
            frame.to_excel(writer,sheet_name=sheet,index=False)
        for ws in writer.book:
            ws.freeze_panes='D2' if ws.title!='Run_Info' else 'A2'
            ws.auto_filter.ref=ws.dimensions
            for c in ws[1]:c.font=Font(bold=True,color='FFFFFF');c.fill=PatternFill('solid',fgColor='183B56')
            for col in ws.columns:
                letter=col[0].column_letter
                ws.column_dimensions[letter].width=min(45,max(15,len(str(col[0].value))+3))
    book=openpyxl.load_workbook(args.output,read_only=True)
    assert book['All_Runs'].max_row==len(runs)+1
    assert book['Epoch_History'].max_row==sum(len(h) for h in history)+1
    print('Saved:',args.output,'| runs:',len(runs),'| epochs:',sum(len(h) for h in history),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--results-dir',type=Path,default=Path('results_cpu_default'))
    p.add_argument('--data-dir',type=Path,default=Path('prepared_data_v2'))
    p.add_argument('--output',type=Path,default=Path('Research_Results.xlsx'))
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--samples',type=int,default=100)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--limit',type=int)
    p.add_argument('--wait-complete',action='store_true')
    p.add_argument('--worker',type=Path)
    p.add_argument('--worker-output',type=Path)
    a=p.parse_args()
    if min(a.threads,a.samples,a.batch_size)<1:p.error('Counts must be positive')
    worker(a) if a.worker else collect(a)
