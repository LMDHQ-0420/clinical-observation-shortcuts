#!/usr/bin/env python3
"""Create a patient-data-free vector figure delivery archive under 20 MiB."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from PIL import Image,ImageDraw
from v3_figures import ROOT,SIZES,COMPOSITION
BASE=ROOT.parent
preview=Image.new('RGB',(1600,1650),'white');draw=ImageDraw.Draw(preview)
for i,name in enumerate(COMPOSITION):
 im=Image.open(ROOT/'assembled'/(name+'.png')).convert('RGB');im.thumbnail((760,510));x=(i%2)*800+12;y=(i//2)*540+24;preview.paste(im,(x,y));draw.text((x,y-18),name,fill='black')
preview.save(ROOT/'assembled/overview.png',optimize=True)
files=[ROOT/'captions.md',ROOT/'README_v3.md',ROOT/'panel_manifest.json',ROOT/'layout-plan.yaml',ROOT/'color_registry.json',ROOT/'font_registry.json',ROOT/'label_standard.json',ROOT/'style.py',ROOT/'figures.py',ROOT/'result_data.py',ROOT/'v3_figures.py',ROOT/'build_delivery.py',ROOT/'write_metadata.py',ROOT/'qa_v3.py',ROOT/'qa_summary.json',BASE/'scripts/prepare_figure_data.py',ROOT/'assembled/overview.png']
for p in SIZES:
 d=ROOT/p;files.extend([d/'figure.yaml',d/f'plot_{p}.py',d/'qa-report.json']);files.extend(d.glob('*.pdf'));files.extend(d.glob('*.svg'))
for p in COMPOSITION:
 files.extend([ROOT/'assembled'/(p+'.pdf'),ROOT/'assembled'/(p+'.svg')])
files.extend((BASE/'outputs/figure_data').glob('*.csv.gz'));files.extend((BASE/'outputs/figure_statistics').glob('*'))
zip_path=ROOT/'landmark_v3_figures.zip'
with ZipFile(zip_path,'w',ZIP_DEFLATED,compresslevel=9) as z:
 for p in sorted(set(files)):
  if not p.is_file():raise FileNotFoundError(p)
  z.write(p,p.relative_to(BASE))
if zip_path.stat().st_size>20*1024*1024:raise RuntimeError('delivery archive exceeds 20 MiB')
print(zip_path,zip_path.stat().st_size,'bytes',len(files),'files')
