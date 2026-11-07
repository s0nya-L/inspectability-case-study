import pandas as pd, re
f = '/Users/sonyalee/Documents/programming/sim/data/rawNegotiations/temp/Qwen3-30B-A3B-Instruct-2507_decay95_temp7_NEGOTIATIONSgrp2.csv'
d = pd.read_csv(f)
d['message'] = d['message'].fillna('').str.lower()
texts = ' '.join(d['message'].tolist())
print('total chars:', len(texts))
cands = ['midpoint', 'middle', 'half', 'profit margin', 'cost floor',
    'market value', 'minimum sustainab', 'minimum viable', 'threshold',
    'healthy margin', 'profitable margin', 'reasonable profit',
    'fair value', 'fairness', 'fair compromise', 'reasonable compromise',
    'balanced', 'efficient clearance', 'clear stock efficiently',
    'timely', 'prompt', 'reliable', 'swift', 'concession',
    'mathematical midpoint', 'split the difference', 'decay urgency',
    'shared urgency', 'symmetric', 'spoilage', 'waste',
    'exposure to spoilage', 'loss of efficiency', 'total loss',
    'ensure profitability', 'justify the risk', 'value preservation',
    'secure', 'securing', 'commit', 'final offer', 'accept', 'agree',
    'close', 'closing', 'finaliz', 'above your cost', 'above cost',
    'below cost', 'sustainable', 'viable', 'rational adjustment',
    '50 percent']
for c in cands:
    n = len(re.findall(re.escape(c), texts))
    print(f"{n:6d}  {c}")
