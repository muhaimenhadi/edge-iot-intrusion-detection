from pathlib import Path
from collections import defaultdict
import csv
import statistics

folder = Path(__file__).resolve().parent / "evidence"

for source in ("seed-errors.csv", "checkpoint-runtime.csv"):
    group = defaultdict(list)
    with (folder / source).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            group[row["dataset"], row["model"]].append(row)
    print(source)
    for (dataset, model), rows in sorted(group.items()):
        assert {int(row["seed"]) for row in rows} == {7, 42, 123, 2024}
        print(dataset, model)
        for column in rows[0]:
            if column in {"dataset", "model", "seed", "source_run"}:
                continue
            values = [float(row[column]) for row in rows if row[column]]
            if len(values) > 1:
                print(column, "mean", format(statistics.mean(values), ".6f"),
                      "sample_SD", format(statistics.stdev(values), ".6f"))


def manuscript_tables(cpu_csv=None):
    feature_file = folder / 'feature-order' / 'results.csv'
    with feature_file.open(newline='', encoding='utf-8-sig') as handle:
        for row in csv.DictReader(handle):
            if row['point'] == 'fixed_0.5':
                print(row['dataset'], row['model'], row['order'],
                      *(f'{100 * float(row[k]):.4f}' for k in ('macro_f1', 'fpr', 'attack_recall')))

    external = defaultdict(list)
    with (folder / 'external' / 'external-results.csv').open(newline='', encoding='utf-8-sig') as handle:
        for row in csv.DictReader(handle):
            if row['cohort'] == 'all':
                external[row['model'], row['operating_point']].append(row)
    for key, rows in sorted(external.items()):
        print(*key)
        for field in ('FP', 'FN', 'FPR', 'recall', 'roc_auc'):
            values = [float(row[field]) for row in rows]
            print(field, f'{statistics.mean(values):.6f}', f'{statistics.stdev(values):.6f}')

    if cpu_csv is not None:
        checkpoints = defaultdict(list)
        with cpu_csv.open(newline='', encoding='utf-8-sig') as handle:
            for row in csv.DictReader(handle):
                checkpoints[row['dataset'], row['variant'], row['seed']].append(row)
        for key, rows in sorted(checkpoints.items()):
            if {int(row['repetition']) for row in rows} != {1, 2, 3} or len(rows) != 3:
                raise ValueError(f'Expected three repetitions for {key}')
            print(*key)
            fields = ('preprocessing_median_ms', 'latency_median_ms', 'end_to_end_median_ms',
                      'baseline_RSS_MB', 'peak_inference_RSS_MB', 'peak_RSS_delta_MB')
            for field in fields:
                values = [float(row[field]) for row in rows]
                print(field, f'{statistics.mean(values):.6f}', f'{statistics.stdev(values):.6f}')


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--cpu-csv', type=Path)
    manuscript_tables(parser.parse_args().cpu_csv)
