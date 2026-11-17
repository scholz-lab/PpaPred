#!/bin/bash
# "CondA" "CondB" "CondC"
for VARIABLE in "LB017"
do
    sbatch Predict.sh $VARIABLE
done
