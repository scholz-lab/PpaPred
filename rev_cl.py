import pandas as pd
import argparse
import os

parser = argparse.ArgumentParser(description="Argument Parser", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument("-f", "--filepath", default=[''], nargs='+', type=str, help="input pattern (string): a pattern to find folder with data to predict.")
args = vars(parser.parse_args())

files = args['filepath']

for f_path in files:
    f_dir = os.path.dirname(f_path)
    f = os.path.basename(f_path)
    f_name = f.split('.')[0]

    cl_org = pd.read_csv(f_path, header=None)

    cl = cl_org.values.reshape(-1,100,2)[:,::-1,:]
    cl = pd.DataFrame(cl.reshape(-1,200))

    cl_org.to_csv(os.path.join(f_dir, 'org_cls', f"{f_name}_org.csv"), header=False, index=False)
    cl.to_csv(os.path.join(f_dir, f"{f_name}.csv"), header=False, index=False)