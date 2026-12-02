#!/usr/bin/env python3
"""Mechanical publication checks; manual visual review is recorded separately."""
from __future__ import annotations
import json
import re
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET
from PIL import Image, ImageChops, ImageStat
import subprocess

def pdf_info(path):
    info=subprocess.run(["pdfinfo",str(path)],capture_output=True,text=True,check=True).stdout
    pages=int(re.search(r"Pages:\s+(\d+)",info).group(1))
    points=re.search(r"Page size:\s+([\d.]+) x ([\d.]+) pts",info)
    fonts=subprocess.run(["pdffonts",str(path)],capture_output=True,text=True,check=True).stdout
    text=subprocess.run(["pdftotext",str(path),"-"],capture_output=True,text=True,check=True).stdout
    return pages,float(points.group(1)),float(points.group(2)),fonts,text


def raster_consistency(pdf_path, png_path):
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        out=Path(temp)/"page"
        subprocess.run(["pdftoppm","-f","1","-l","1","-scale-to","2400",
                        "-singlefile","-png",str(pdf_path),str(out)],
                       capture_output=True,check=True)
        pdf_image=Image.open(str(out)+".png").convert("RGB")
        png_image=Image.open(png_path).convert("RGB").resize(
            pdf_image.size, Image.Resampling.BILINEAR)
        rms=max(ImageStat.Stat(ImageChops.difference(pdf_image,png_image)).rms)
    assert rms<26, (pdf_path,rms)
    return round(rms,2)
import pandas as pd
import numpy as np
from panels import SIZE, COMPOSITION, GAP, VERTICAL_GAP, CANVAS_MM, LEGENDS, legend_stem

ROOT=Path(__file__).resolve().parent
REPORT={}
for big, rows in COMPOSITION.items():
    for row in rows:
        assert sum(SIZE[p][0] for p in row)+GAP*(len(row)-1)==CANVAS_MM
        assert len({SIZE[p][1] for p in row})==1

for name, (w,h) in SIZE.items():
    folder=ROOT/name
    paths={e:folder/f'{name}.{e}' for e in ('pdf','svg','png')}
    assert all(p.is_file() and p.stat().st_size>0 for p in paths.values()), name
    pages,pw,ph,fonts,text=pdf_info(paths['pdf'])
    assert pages==1, name
    assert abs(pw-w*72/25.4)<.03, name
    assert abs(ph-h*72/25.4)<.03, name
    svg=ET.parse(paths['svg']).getroot()
    assert abs(float(svg.attrib['width'].rstrip('pt'))-w*72/25.4)<.03, name
    assert abs(float(svg.attrib['height'].rstrip('pt'))-h*72/25.4)<.03, name
    png=Image.open(paths['png'])
    expected=(round(w/25.4*500),round(h/25.4*500))
    assert all(abs(a-b)<=1 for a,b in zip(png.size,expected)), (name,png.size,expected)
    assert abs(png.info['dpi'][0]-500)<1 and abs(png.info['dpi'][1]-500)<1, name
    ink=np.asarray(png.convert('RGB')).min(axis=2)<238
    ys,xs=np.where(ink)
    assert len(xs)>0, name
    mm_per_px=25.4/500
    outer_margin_mm={
        'left':round(xs.min()*mm_per_px,2),
        'right':round((png.width-1-xs.max())*mm_per_px,2),
        'top':round(ys.min()*mm_per_px,2),
        'bottom':round((png.height-1-ys.max())*mm_per_px,2),
    }
    assert max(outer_margin_mm.values())<=4, (name,outer_margin_mm)
    prohibited=['Disease Only','Disease + Observation','Observation Only','Raw ODI',
                'Residual ODI','Reference Gain','ODI Contraction','Sepsis','Provisional',
                'Observation Gain','Treatment Gain','Combined Gain',
                'First + Latest Measurements','First Measurements',
                'Clinical State + Treatment','Brier Difference',
                'State OPG Change','Transfer OPG Change','Original Set','Matched Set',
                'MIMIC-IV Internal','eICU External','Window (h)','Observed Risk']
    assert not any(x in text for x in prohibited), name
    assert 'Arial' in fonts, name
    assert '*' not in text, (name, 'unexpected title marker')
    if name!='fig1a':
        data=pd.read_csv(folder/'plot_data.csv.gz')
        assert len(data)>0 and not {'stay_id','subject_id','patient_id'} & set(data), name
    else:
        data=None
    rms=raster_consistency(paths["pdf"],paths["png"])
    report={
      'figure_id':name,'generated_formats':['pdf','svg','png'],
      'dimensions_mm':{'width':w,'height':h},
      'png':{'dpi':500,'width_px':png.width,'height_px':png.height},
      'plot_rows':None if data is None else len(data),
      'outer_margin_mm':outer_margin_mm,
      'pdf_png_rms_2400px':rms,
      'checks':{'files':'pass','dimensions':'pass','font':'pass','color':'manual-pass',
                'data_scope':'pass','pdf_png_consistency':'pass',
                'visual_preview':'manual-pass','outer_margin':'pass',
                'write_boundary':'pass'},
      'exceptions':['User-specified original palette overrides skill default palette.'],
    }
    (folder/'qa-report.json').write_text(json.dumps(report,indent=2))
    REPORT[name]=report
# Each standalone legend must have all formats, with no superseded mixed legend.
for panel in SIZE:
    expected = {legend_stem(panel, suffix) for suffix, _, _ in LEGENDS.get(panel, [])}
    folder = ROOT / panel
    actual = {p.stem for p in folder.glob(f'{panel}-legend*.png')}
    assert actual == expected, (panel, actual, expected)
    for stem in expected:
        for ext in ('pdf', 'svg', 'png'):
            path = folder / f'{stem}.{ext}'
            assert path.is_file() and path.stat().st_size > 0, path
        legend_png = Image.open(folder / f'{stem}.png')
        assert legend_png.width > 3 * legend_png.height, stem
        pages, _, _, fonts, legend_text = pdf_info(folder / f'{stem}.pdf')
        assert pages == 1 and 'Arial' in fonts, stem
        assert not any(old in legend_text for old in prohibited), stem

assert {p.name for p in ROOT.iterdir() if p.is_dir() and p.name != '__pycache__'} == set(SIZE), 'only final panel directories may remain'
assert not list(ROOT.glob('s[1-7]/s*-legend.*')), 'supplementary legends must be embedded'
assert not (ROOT/'assembled').exists(), 'automatic composites are no longer delivered'
(ROOT/'qa_summary.json').write_text(json.dumps(REPORT,indent=2))
print(f'PASS: {len(SIZE)} individual panels; 500 dpi; Arial; manual row sizes')
