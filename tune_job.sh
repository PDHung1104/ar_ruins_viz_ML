#!/bin/bash
#!/bin/bash
#SBATCH --job-name=capstone_tune
#SBATCH --mem=32gb
#SBATCH --time=12:00:00
#SBATCH --output=logs/capstone_tune_%j.log
#SBATCH --error=logs/capstone_tune_%j.log
#SBATCH --gpus=h100-96:1
#SBATCH --mail-user=dinhhung.phan@u.nus.edu
#SBATCH --mail-type=BEGIN,END,FAIL
echo "Running job!"
echo "We are running on $(hostname)"
echo "Job started at $(date)"
# Actual "job"
python main.py --mode tune --trials 50 --hyper_param_path hyper_param.json
# This is useful to know (in the logs) when the job ends
echo "Job ended at $(date)"
