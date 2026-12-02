import argparse
import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.utils.class_weight import compute_class_weight

def canonical_category(value):

    if pd.isna(value):
        return '<missing>'
    s = str(value).strip()
    if s.lower() in ['', '-', 'nan', 'none', 'null', 'na']:
        return '<missing>'
    if re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?', s):
        d = Decimal(s)
        return '0' if d == 0 else format(d.normalize(), 'f')
    return s

def prepare(path, name, output, split_seed, split_mode='grouped'):
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip()
    target, alternate = ('label', 'type') if name == 'ton_iot' else ('Attack_label', 'Attack_type')
    if target not in df or alternate not in df:
        raise ValueError('Required target columns absent: ' + str(path))
    y = pd.to_numeric(df[target], errors='raise')
    if y.isna().any() or set(y.unique()) != {0, 1}:
        raise ValueError('Expected verified binary labels 0=normal, 1=attack')
    original_type = df[alternate].astype(str)

    normal_names = {'normal', 'benign'}
    normal_rows = original_type.str.strip().str.lower().isin(normal_names)
    if not np.array_equal(normal_rows.to_numpy(), (y == 0).to_numpy()):
        raise ValueError('Binary/type label mapping inconsistent; inspect source')
    drop = [target, alternate] + [c for c in df if c.startswith('Unnamed:')]
    if name == 'ton_iot':
        drop += ['src_ip', 'dst_ip', 'dns_query', 'ssl_subject', 'ssl_issuer',
                 'http_uri', 'http_user_agent', 'weird_addl']
    else:
        drop += ['frame.time', 'ip.src_host', 'ip.dst_host', 'arp.src.proto_ipv4',
                 'arp.dst.proto_ipv4', 'http.file_data', 'http.request.uri.query',
                 'http.referer', 'http.request.full_uri', 'tcp.payload', 'tcp.options',
                 'dns.qry.name', 'mqtt.msg', 'mqtt.topic', 'tcp.ack_raw', 'tcp.seq',
                 'icmp.checksum', 'tcp.checksum', 'mbtcp.trans_id', 'udp.stream']
    X = df.drop(columns=list(dict.fromkeys(drop)), errors='ignore').copy()

    cat_schema = (['proto','service','conn_state','dns_AA','dns_RD','dns_RA','dns_rejected',
                   'ssl_version','ssl_cipher','ssl_resumed','ssl_established','http_method',
                   'http_version','http_orig_mime_types','http_resp_mime_types','weird_name',
                   'weird_notice'] if name == 'ton_iot' else
                  ['http.request.method','http.request.version','mqtt.protoname'])
    categorical = [c for c in cat_schema if c in X]
    numeric = [c for c in X if c not in categorical]
    invalid = pd.Series(False, index=X.index)
    invalid_counts = {}
    for c in numeric:
        raw = X[c].astype('string').str.strip()
        missing = raw.isna() | raw.str.lower().isin(['','-','nan','null','none','na'])
        hexmask = raw.str.match(r'^0[xX][0-9a-fA-F]+$', na=False)
        raw.loc[hexmask] = raw.loc[hexmask].map(lambda v: str(int(v,16)))
        values = pd.to_numeric(raw.mask(missing), errors='coerce')
        malformed = values.isna() & ~missing
        invalid_counts[c] = int(malformed.sum())
        invalid |= malformed
        X[c] = values.astype(float)
    invalid_rows = np.flatnonzero(invalid.to_numpy())
    X = X.loc[~invalid].copy()
    y = y.loc[X.index]
    original_type = original_type.loc[X.index]
    X[numeric] = X[numeric].replace([np.inf, -np.inf], np.nan)
    for c in categorical:
        X[c] = X[c].map(canonical_category)
    source_rows = X.index.to_numpy()

    hashes = pd.util.hash_pandas_object(X, index=False)
    conflicting = pd.DataFrame({'h': hashes, 'y': y}).groupby('h').y.nunique()
    bad = set()
    for h in conflicting[conflicting > 1].index:
        candidates = X.loc[hashes == h].copy()
        candidates['_binary_target_check'] = y.loc[candidates.index]
        if candidates.groupby(list(X.columns), dropna=False)['_binary_target_check'].nunique().gt(1).any():
            bad.add(h)
    keep = ~hashes.isin(bad) & ~X.duplicated(keep='first')
    excluded_conflicts = int(hashes.isin(bad).sum())
    X = X.loc[keep].reset_index(drop=True)
    y = y.loc[keep].to_numpy(dtype=np.int64)
    types = original_type.loc[keep].to_numpy(dtype=str)
    source_rows = source_rows[keep.to_numpy()]
    ids = np.arange(len(X))

    signatures = X.copy()
    for c in numeric:
        signatures[c] = signatures[c].map(lambda v: '<missing>' if pd.isna(v) else format(v,'.4g'))
    group_keys = pd.util.hash_pandas_object(signatures, index=False).to_numpy()
    if split_mode == 'grouped':
        group_table = pd.DataFrame({'group':group_keys,'y':y}).groupby('group').y.mean()
        groups = group_table.index.to_numpy()
        labels = (group_table.to_numpy() >= .5).astype(int)
        gtrain,gheld = train_test_split(groups,test_size=.30,stratify=labels,random_state=split_seed)
        held_labels = (group_table.loc[gheld].to_numpy() >= .5).astype(int)
        gval,gtest = train_test_split(gheld,test_size=.50,stratify=held_labels,random_state=split_seed)
        train,val,test = [ids[np.isin(group_keys,g)] for g in [gtrain,gval,gtest]]
    else:
        train, held = train_test_split(ids, test_size=.30, stratify=y, random_state=split_seed)
        val, test = train_test_split(held, test_size=.50, stratify=y[held], random_state=split_seed)

    numeric = [c for c in numeric if X.iloc[train][c].notna().any()]
    transform = ColumnTransformer([
        ('numeric', Pipeline([('impute', SimpleImputer(strategy='median')),
                              ('scale', StandardScaler())]), numeric),
        ('categorical', OneHotEncoder(handle_unknown='infrequent_if_exist',
                                     min_frequency=10, max_categories=32,
                                     sparse_output=False, dtype=np.float32), categorical)
    ], remainder='drop', sparse_threshold=0)
    pipeline = Pipeline([('transform', transform), ('variance', VarianceThreshold())])
    arrays = {'train': pipeline.fit_transform(X.iloc[train]),
              'validation': pipeline.transform(X.iloc[val]),
              'test': pipeline.transform(X.iloc[test])}

    arrays = {s: np.ascontiguousarray(a, dtype=np.float32) for s,a in arrays.items()}
    seen_vectors = set(row.tobytes() for row in arrays['train'])
    exclusions = {}
    final_ids = {'train': train, 'validation': val, 'test': test}
    excluded_source = {}
    for split in ['validation','test']:
        retained = []
        removed = []
        for i,row in enumerate(arrays[split]):
            key = row.tobytes()
            if key in seen_vectors:
                removed.append(i)
            else:
                retained.append(i)
                seen_vectors.add(key)
        exclusions[split] = len(removed)
        excluded_source[split] = source_rows[final_ids[split][removed]].tolist()
        final_ids[split] = final_ids[split][retained]
        arrays[split] = arrays[split][retained]
    train, val, test = final_ids['train'], final_ids['validation'], final_ids['test']
    vector_sets = {s: set(row.tobytes() for row in a) for s,a in arrays.items()}
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        assert not vector_sets[a] & vector_sets[b], 'Transformed overlap remains'
    assert all(set(y[ix]) == {0,1} for ix in [train,val,test])
    folder = output / name
    folder.mkdir(parents=True, exist_ok=False)
    for split, ix in [('train', train), ('validation', val), ('test', test)]:
        a = arrays[split].astype(np.float32)
        if not np.isfinite(a).all():
            raise ValueError('Non-finite transformed data')
        np.savez_compressed(folder / (split + '.npz'), X=a, y=y[ix],
                            source_row=source_rows[ix], attack_type=types[ix], similarity_group=group_keys[ix])
    joblib.dump(pipeline, folder / 'preprocessor.joblib')
    weights = compute_class_weight(class_weight='balanced', classes=np.array([0, 1]), y=y[train])
    names = pipeline[:-1].get_feature_names_out()[pipeline[-1].get_support()].tolist()
    manifest = dict(dataset=name, source=str(path.resolve()),
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), split_seed=split_seed,
        label_mapping={'0': 'normal', '1': 'attack'}, original_rows=len(df),
        preprocessing_version=3, split_mode=split_mode,
        similarity_group_rule='Canonical categories and 4-significant-digit numeric inputs; input-only heuristic, not sessions',
        kept_rows=sum(len(ix) for ix in final_ids.values()),
        malformed_numeric_counts=invalid_counts, malformed_source_rows=invalid_rows.tolist(),
        transformed_holdout_exclusions=exclusions, excluded_holdout_source_rows=excluded_source,
        post_transform_cross_split_overlap=0,
        conflicting_rows_removed=excluded_conflicts,
        removed_rows_total=len(df)-sum(len(ix) for ix in final_ids.values()),
        dropped_columns=[c for c in df if c not in X.columns], feature_names=names,
        class_weights={str(i): float(w) for i, w in enumerate(weights)},
        split_counts={s: {'normal': int((y[ix] == 0).sum()), 'attack': int((y[ix] == 1).sum())}
                      for s, ix in [('train', train), ('validation', val), ('test', test)]},
        limitations=['Random flow-level split does not establish device/session/time generalization.',
                     'Input-only holdout decontamination changes test population and final split ratios; exclusions are logged.',
                     'Feature order is not a chronological sequence.',
                     'Identifier/text exclusions are a documented baseline policy, not proof of no leakage.'])
    (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(name, 'prepared:',manifest['kept_rows'],'rows;',len(names),'features;',split_mode,flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--split-seed', type=int, default=31415)
    parser.add_argument('--split-mode',choices=['grouped','random'],default='grouped')
    args = parser.parse_args()
    for name, filename in [('ton_iot', 'train_test_network.csv'),
                           ('edge_iiot', 'ML-EdgeIIoT-dataset.csv')]:
        prepare(args.data_dir / filename, name, args.output_dir, args.split_seed,args.split_mode)

if __name__ == '__main__':
    main()
