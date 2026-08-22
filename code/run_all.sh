#!/bin/bash
# Paper 3 full pipeline. Usage: ./run_all.sh MODEL_KEY N_PROMPTS MAXNEW N_TEST
# e.g. ./run_all.sh q7 60 200 12
set -e
KEY=${1:-q05}; N=${2:-60}; MAXNEW=${3:-200}; NTEST=${4:-12}
export BUDGET=${BUDGET:-100000}   # GPU: no per-call budget needed

echo "=== [0] access check ==="
python3 -c "
import os,sys
from transformers import AutoTokenizer
from pipeline import MODELS
k='$KEY'
AutoTokenizer.from_pretrained(MODELS[k], token=os.environ.get('HF_TOKEN'))
print(f'{k}: access OK')
"
echo "=== [0b] preflight: generator correctness on this architecture ==="
python3 pipeline.py preflight $KEY

echo "=== [1] record (7 domains x $N prompts) ==="
python3 pipeline.py record $KEY $N $MAXNEW
echo "=== [2] references (verify argmax==emitted ~100%) ==="
python3 pipeline.py ref $KEY
echo "=== [3] lens training at 3 fractional depths ==="
python3 -c "
from pipeline import MODELS, load_model
import json
m,_ = load_model('$KEY'); NL = m.config.num_hidden_layers
json.dump([max(2,int(f*NL)) for f in (0.33,0.5,0.67)], open('depths_$KEY.json','w'))
print('depths:', json.load(open('depths_$KEY.json')))
"
for D in $(python3 -c "import json;print(' '.join(map(str,json.load(open('depths_$KEY.json')))))"); do
  python3 pipeline.py train $KEY $D
  echo "=== [4] open-loop sweep at depth $D ==="
  python3 pipeline.py sweep $KEY $D
done
echo "=== [5] closed-loop: self-check + gate cells at middle depth ==="
DMID=$(python3 -c "import json;print(json.load(open('depths_$KEY.json'))[1])")
python3 pipeline.py closed $KEY $DMID resync 1 2 60 prose      # equivalence self-check
for TAU in 0.7 0.85; do
  python3 pipeline.py closed $KEY $DMID gate $TAU $NTEST $MAXNEW
done
echo "=== [6] scoring ==="
python3 pipeline.py score $KEY
echo "=== DONE $KEY ==="
