"""Strip real PID values from a dataset and replace with mock identifiers. This 
is critical to ensure privacy of participants who would otherwise be identifiable 
on Prolific.
"""

# when running the script, should we actually write the data?
# note that this is useful for debugging to simply obtain spoof
# logs of what would have happened.
__FLAG_WRITE = True

import hydra
from omegaconf import DictConfig, OmegaConf
from loguru import logger

import os, glob
import numpy as np
import pandas as pd
import json, csv
from pathlib import Path

import model

from typing import List, Dict

def generate_id(n_size: int, used: List | np.ndarray) -> str:
    """Generate an anonymised identifier.
    
    Parameters
    ----------
    n_size : int
        Size of the identifier.
    used : List | np.ndarray
        Previously used identifiers (to avoid duplicate assignments).
    
    Returns
    -------
    identifier : str
        Anonymised identifier.
    """
    
    # setup allowed data
    allowed = np.array('a b c d e f g h i j k l m n o p q r s t u v w x y z 0 1 2 3 4 5 6 7 8 9'.split(' '))
    
    while True:
        idx = ''.join(list(np.random.choice(allowed, size = (n_size,))))
        
        # check validity
        if idx not in used:
            break
    
    return idx

def rename_file(old: str, new: str) -> str:
    """Rename a file.
    
    Notes
    -----
    Triggers only if internal :py:attr:`~__FLAG_WRITE` is `True`. Otherwise, 
    produces logs, but does not write any data. Useful for debugging.
    
    Parameters
    ----------
    old : str
        Old file name.
    new : str
        New file name.
    
    Returns
    -------
    out : str
        Output file name.
    """
    
    if __FLAG_WRITE:
        os.rename(old, new)
        print(f'{old} -> {new}')
        return new
    else:
        print(f'[no-write] {old} -> {new}')
        return old

def sanitise_file(file: str, map: Dict[str, str], raw: bool = False) -> Dict[str, str]:
    """Sanitise all participant identifiers in a csv or tsv file.
    
    Notes
    -----
    Triggers only if internal :py:attr:`~__FLAG_WRITE` is `True`. Otherwise, 
    produces logs, but does not write any data. Useful for debugging.
        
    Parameters
    ----------
    file : str
        File to sanitise.
    map : Dict[str, str]
        Map of `{old_identifier: anonymous_identifier}` pairs.
    raw : bool, default=False
        Is this a raw data file, i.e. a csv?
    
    Returns
    -------
    map : Dict[str, str]
        Map that, if required, is extended by new identifiers.    
    """
    
    # prepare arguments
    if raw:
        kwargs = dict(
            sep = ',',
        )
    else:
        kwargs = dict(
            sep = '\t',
            quoting = csv.QUOTE_NONE
        )
    
    # load file
    df = pd.read_csv(
        file, 
        **kwargs
    )
    
    # check for fields
    fields = [
        'pid', 'prolific_pid', 'Participant id'
    ]
    
    for field in fields:
        if field in df:
            if __FLAG_WRITE:
                olds = df[field].tolist()
                news = []
                
                for old in olds:
                    if old in map:
                        news.append(map[old])
                    else:
                        keys = list(map.keys())
                        new = generate_id(
                            len(keys[0]),
                            keys
                        )
                        
                        news.append(new)
                        map[old] = new
                
                df[field] = news
                print(f'{file}: rewrote {field}')
            else:
                print(f'[no-write] {field}: rewrote {field}.')
    
    # save file
    if __FLAG_WRITE:
        df.to_csv(
            file, 
            index = False,
            header = True,
            **kwargs
        )
    
    return map

@hydra.main(config_path = 'conf', config_name = 'config', version_base = None)
def main(cfg: DictConfig) -> None:
    """Start analysis workflow.
    
    Parameters
    ----------
    cfg : DictConfig
        Hydra configuration describing workflow.
    """
    
    # load dataset
    data = model.dataset.Dataset(
        cfg, logger
    ).load()
    
    # remap subject identities
    subs = data.subject_df.sid.to_numpy()
    orig = data.subject_df.pid.to_numpy()
    anon = []

    for i in range(len(orig)):
        anon.append(
            generate_id(
                len(orig[0]), 
                anon
            )
        )
    
    anon = np.array(anon)
    
    map = {
        old_pid: new_pid
        for old_pid, new_pid in zip(orig, anon)
    }
    
    # verify
    assert np.unique(subs.shape[0]) == np.unique(orig.shape[0])
    assert np.unique(subs.shape[0]) == np.unique(anon.shape[0])
    
    """
    clean up source data, including
    
    ./sourcedata/pavlovia/*.csv
    ./sourcedata/prolific/*.csv
    """
    
    # pavlovia
    for root, dirs, files in os.walk(data.bids_root / Path('sourcedata') / Path('pavlovia')):
        for file in files:
            # check validity
            if file.split('.')[-1] != 'csv': continue
            
            # obtain old and new file names
            new_file = file.split('_')
            old_pid = new_file[3]
            new_pid = map[old_pid]
            new_file[3] = new_pid
            new_file = '_'.join(new_file)
            
            # anonymise
            new_file = rename_file(
                Path(root) / Path(file),
                Path(root) / Path(new_file)
            )
            
            map = sanitise_file(
                new_file,
                map,
                raw = True
            )
    
    # prolific
    for root, dirs, files in os.walk(data.bids_root / Path('sourcedata') / Path('prolific')):
        for file in files:
            # check validity
            if file.split('.')[-1] != 'csv': continue
            
            # anonymise
            map = sanitise_file(
                Path(root) / Path(file),
                map,
                raw = True
            )
    
    """
    clean up participant data, including
    
    ./sub-${SUB}/*.tsv
    ./sub-${SUB}/*.json
    """
    
    for top in data.bids_root.glob('sub-*/'):
        for root, dirs, files in os.walk(top):
            for file in files:
                # check validity
                ftype = file.split('.')[-1]
                if ftype not in ['tsv', 'json']: continue
                
                # anonymise
                if ftype == 'tsv':
                    # handle tsv file
                    map = sanitise_file(
                        Path(root) / Path(file),
                        map,
                        raw = False
                    )
                else:
                    with open(Path(root) / Path(file), 'r') as f:
                        sidecar = json.load(f)
                    
                    sources = sidecar['RawSources']
                    new_sources = []
                    
                    for source in sources:
                        args = source.split('_')
                        pid_old = args[3]
                        pid_new = map[pid_old]
                        args[3] = pid_new
                        new_sources.append('_'.join(args))
                    
                    sidecar['RawSources'] = new_sources
                    
                    if __FLAG_WRITE:
                        with open(Path(root) / Path(file), 'w') as f:
                            json.dump(sidecar, f, indent = 4, sort_keys = False)
                        print(f'rewrote {file}')
                    else:
                        print(f'[no-write] rewrote {file}')
    
    """
    clean up participant record, including
    
    ./participants.tsv
    ./derivatives/participants.tsv
    """
    
    # handle tsv files
    tsvs = [
        data.bids_root / Path('participants.tsv'),
        data.bids_root / Path('derivatives') / Path('participants.tsv'),
    ]
    
    for tsv in tsvs:
        map = sanitise_file(
            tsv,
            map,
            raw = False
        )
    
    """
    clean up dataset record, including
    
    ./dataset_description.json
    """
    
    jsons = [
        data.bids_root / Path('dataset_description.json'),
    ]
    
    for js in jsons:
        with open(js, 'r') as f:
            sidecar = json.load(f)
        
        sources = sidecar['SourceDatasets']
        new_sources = []
        
        for comb in sources:
            source = comb['URL']
            
            args = source.split('_')
            pid_old = args[3]
            pid_new = map[pid_old]
            args[3] = pid_new
            comb['URL'] = '_'.join(args)
            new_sources.append(comb)
        
        sidecar['SourceDatasets'] = new_sources

        if __FLAG_WRITE:
            with open(js, 'w') as f:
                json.dump(sidecar, f, indent = 4, sort_keys = False)
                print(f'rewrote {js}')
        else:
            print(f'[no-write] rewrote {js}')

if __name__ == '__main__':
    main()