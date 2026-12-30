#!/usr/bin/env bash
#SBATCH --job-name=kg-v2-h100
#SBATCH --account=cmtc-phys
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:h100:1
#SBATCH --output=run-%j.log
exec bash benchmarks/paper_v2.sh h100 "$@"
