"""Patchwise LSTM placements in the 12-block DINOv3 encoder, shared by both stages."""

import math

PLACEMENTS = {
    'E1_b3': (3,),
    'E1_b6': (6,),
    'E1_b9': (9,),
    'E1_b9_12': (9, 12),
    'E1_b6_9_12': (6, 9, 12),
    'E1_b3_6_9_12': (3, 6, 9, 12),
}
SKIP_CONDITION = 'E1_b3_skip'
SKIP_CONTROLS = {
    SKIP_CONDITION: 'E1_b3',
    'E1_b6_skip': 'E1_b6',
    'E1_b9_skip': 'E1_b9',
    'E1_b3_6_9_skip': 'E1_b3_6_9',
    'E1_b12_skip': 'E1',
    'E1_b3_6_9_12_skip': 'E1_b3_6_9_12',
}
SKIP_PLACEMENT_SUITE = ('E1_b3_6_9', 'E1_b6_skip', 'E1_b9_skip', 'E1_b3_6_9_skip')
FINAL_SKIP_SUITE = ('E1_b12_skip', 'E1_b3_6_9_12_skip')
RELATION_LOSS_WEIGHTS = {
    'E1_b12_skip_rel_base': (0.0, 0.0),
    'E1_b12_skip_rel_intra': (10.0, 0.0),
    'E1_b12_skip_rel_cross': (0.0, 4.0),
    'E1_b12_skip_rel_both': (10.0, 4.0),
}
RELATION_LOSS_SUITE = tuple(RELATION_LOSS_WEIGHTS)
SKIP_CONTROLS.update({condition: 'E1' for condition in RELATION_LOSS_SUITE})
PLACEMENT_BLOCKS = {**PLACEMENTS, 'E1_b3_6_9': (3, 6, 9)}
PLACEMENT_BLOCKS.update({skip: ((12,) if control == 'E1' else PLACEMENT_BLOCKS[control]) for skip, control in SKIP_CONTROLS.items()})

# These arms keep the same final residual LSTM and differ only in training.
from tools.memory_ablation_conditions import CONDITIONS as MEMORY_ABLATION_CONDITIONS, label as memory_label
from tools.sequence_length_conditions import CONDITIONS as SEQUENCE_LENGTH_CONDITIONS, label as sequence_label

SKIP_CONTROLS.update({condition: 'E1' for condition in MEMORY_ABLATION_CONDITIONS})
PLACEMENT_BLOCKS.update({condition: (12,) for condition in MEMORY_ABLATION_CONDITIONS})
SKIP_CONTROLS.update({condition: 'E1' for condition in SEQUENCE_LENGTH_CONDITIONS})
PLACEMENT_BLOCKS.update({condition: (12,) for condition in SEQUENCE_LENGTH_CONDITIONS})


def relation_weights(condition, intra_weight=10.0, cross_weight=4.0):
    """Apply the shared experiment coefficients only to each arm's enabled terms."""
    if any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
           for value in (intra_weight, cross_weight)):
        raise ValueError('Relation suite coefficients must be finite and positive')
    intra, cross = RELATION_LOSS_WEIGHTS[condition]
    return (float(intra_weight) if intra else 0.0, float(cross_weight) if cross else 0.0)


def placement_label(condition: str) -> str:
    if condition in SEQUENCE_LENGTH_CONDITIONS:
        return sequence_label(condition)
    if condition in MEMORY_ABLATION_CONDITIONS:
        return memory_label(condition)
    layers = '・'.join(str(block) for block in PLACEMENT_BLOCKS[condition])
    connection = '、学習可能な残差接続' if condition in SKIP_CONTROLS else ''
    if condition == 'E1_b3_6_9':
        connection = '、置換対照'
    if condition in RELATION_LOSS_WEIGHTS:
        objective = {'E1_b12_skip_rel_base': '基本損失', 'E1_b12_skip_rel_intra': '基本＋Intra',
                     'E1_b12_skip_rel_cross': '基本＋Cross', 'E1_b12_skip_rel_both': '基本＋Intra＋Cross'}
        connection += '、' + objective[condition]
    return f'E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM（{layers}層後{connection}）'
