set -e
tar xzf ae_models.tar.gz
python kc_sweep2.py spectrum fly 250000 specfly250k
python kc_sweep2.py latent fly,flyread,flyfull 250000 latent250k
python kc_sweep2.py spectrum flyread,flyfull 1000,2000,5000,10000,20000,50000,100000 spectrain
