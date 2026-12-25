#!/usr/bin/env python3
"""Read an existing training log. Does not create a new validation-set name.

The training loop writes validation accuracy from data_path_val. Both
run_cascade_ablation.sh and run_mvlt_cascade_train.sh set that path to
./data/evaluation, and test_full reads IIIT5k_3000, SVT, IC13_857,
IC15_1811, SVTP and CUTE80 from the same root. If those folders are the
six test sets, the logged Val. Acc. selected the checkpoint on the test set.
"""

import argparse
import re
from pathlib import Path

FOLDERS = ('IIIT5k_3000', 'SVT', 'IC13_857', 'IC15_1811', 'SVTP', 'CUTE80')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--log', required=True, help='training log.txt from the Table 1 run')
    p.add_argument('--data_path_val', default='./data/evaluation')
    args = p.parse_args()

    text = Path(args.log).read_text(encoding='utf-8', errors='replace')
    points = [(int(i), float(a)) for i, a in re.findall(
        r'\[(\d+)/\d+\] iter Accuracy: ([0-9.]+)', text)]
    if not points:
        raise SystemExit('no "[iter/num] iter Accuracy" lines in this log')

    best_iter, best_acc = max(points, key=lambda x: x[1])
    final_iter, final_acc = points[-1]
    print(f'logged points: {len(points)}')
    print(f'highest logged accuracy: iter {best_iter}  acc {best_acc:.5f}')
    print(f'last logged accuracy: iter {final_iter}  acc {final_acc:.5f}')
    for want in (17000, 20000, 19999):
        hit = [a for i, a in points if i == want]
        if hit:
            print(f'iter {want}: {hit[-1]:.5f}')

    root = Path(args.data_path_val)
    print(f'data_path_val: {root}')
    for name in FOLDERS:
        path = root / name
        print(f'  {name}: {"present" if path.exists() else "missing"}')
    print('These six folders are the test benchmarks used by test_full.')
    print('The training log records evaluate() on data_path_val, and the printed line calls them test images.')
    print('If this root is the six test sets, the manuscript must say the checkpoint was selected on the test set.')
    print('Table 3 94.1% is one-decimal validation accuracy. 94.05% is the six-set weighted test accuracy.')
    print('Use 17K in the text only when this log shows the submitted weights are the highest validation point.')
    print('Use 20K only when the submitted file is the final iteration, and replace Table 1 with that file\'s six-set numbers.')

    print('')
    print('Vocabulary from main_mvlt_cascade.py and TokenLabelConverter:')
    chars = '0123456789abcdefghijklmnopqrstuvwxyz'
    print(f'  character set: {len(chars)}')
    print('  extra tokens: [GO] and [s]. There is no separate PAD id.')
    print(f'  num_char_class: {len(chars) + 2}')
    print('')
    print('Paper §4.1 Full (step1): scripts/run_step1_cascade_train.sh —')
    print('  20K iter, batch 32/GPU, warmup 2000, blr 2.5e-6, val=data/evaluation,')
    print('  Full CA+DE+DR, --no_cls_gate, cascade_lr_mult 10, seed 0.')
    print('Legacy ablation: run_cascade_ablation.sh (now also bs=32/GPU if using lib_gpu.sh).')
    print('Other: run_mvlt_cascade_train.sh 40K iter — do not mix with §4.1 in the manuscript.')
    print('Match the protocol block to this log; do not mix batch sizes or iteration counts.')


if __name__ == '__main__':
    main()
