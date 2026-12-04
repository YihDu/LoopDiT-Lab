#!/usr/bin/env python3
"""Compile the research atlas using the shared registry validator."""
import argparse
import json
from pathlib import Path
from loopdit.evaluation.registry import compile_experiment_registry, write_compiled_registry

ROOT = Path(__file__).resolve().parents[1]

def compile_atlas(base=ROOT / 'configs/base_setting.yaml', atlas=ROOT / 'configs/experiment_atlas.yaml', output=ROOT / 'configs/compiled_atlas'):
    rows = compile_experiment_registry(base, atlas)
    out_path = Path(output)
    jsonl_path = out_path / 'ATLAS_REGISTRY.jsonl'
    write_compiled_registry(rows, compiled_dir=out_path, registry_jsonl_path=jsonl_path)
    # Normalize paths relative to repo ROOT when inside ROOT so registry is checkout-independent.
    norm_lines = []
    for line in jsonl_path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        for key in ('train_config_path',):
            p = Path(rec[key])
            if p.is_absolute() and p.is_relative_to(ROOT):
                rec[key] = p.relative_to(ROOT).as_posix()
        for ev in rec.get('eval_configs', []):
            ep = Path(ev['config_path'])
            if ep.is_absolute() and ep.is_relative_to(ROOT):
                ev['config_path'] = ep.relative_to(ROOT).as_posix()
        norm_lines.append(json.dumps(rec, ensure_ascii=True))
    jsonl_path.write_text('\n'.join(norm_lines) + '\n', encoding='utf-8')
    return rows

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, default=ROOT / 'configs/base_setting.yaml')
    p.add_argument('--atlas', type=Path, default=ROOT / 'configs/experiment_atlas.yaml')
    p.add_argument('--output', type=Path, default=ROOT / 'configs/compiled_atlas')
    a = p.parse_args()
    print(f'Compiled {len(compile_atlas(a.base, a.atlas, a.output))} arms into {a.output}')

if __name__ == '__main__':
    main()
