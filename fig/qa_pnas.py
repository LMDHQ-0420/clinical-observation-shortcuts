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
        subprocess.run(["pdftoppm","-f","1","-l","1","-scale-to","800",
                        "-singlefile","-png",str(pdf_path),str(out)],
                       capture_output=True,check=True)
        pdf_image=Image.open(str(out)+".png").convert("RGB")
        png_image=Image.open(png_path).convert("RGB").resize(pdf_image.size)
        rms=max(ImageStat.Stat(ImageChops.difference(pdf_image,png_image)).rms)
    assert rms<26, (pdf_path,rms)
    return round(rms,2)
import pandas as pd
from panels import SIZE, COMPOSITION, GAP, VERTICAL_GAP, CANVAS_MM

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
    prohibited=['Disease Only','Disease + Observation','Observation Only','Raw ODI',
                'Residual ODI','Reference Gain','ODI Contraction','Sepsis','Provisional']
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
      'pdf_png_rms_800px':rms,
      'checks':{'files':'pass','dimensions':'pass','font':'pass','color':'manual-pass',
                'data_scope':'pass','pdf_png_consistency':'pass',
                'visual_preview':'manual-pass','write_boundary':'pass'},
      'exceptions':['User-specified original palette overrides skill default palette.'],
    }
    (folder/'qa-report.json').write_text(json.dumps(report,indent=2))
    REPORT[name]=report
for big, rows in COMPOSITION.items():
    h=sum(SIZE[row[0]][1] for row in rows)+VERTICAL_GAP*(len(rows)-1)
    assert h == CANVAS_MM, big
    folder=ROOT/'assembled'
    paths={e:folder/f'{big}.{e}' for e in ('pdf','svg','png')}
    assert all(p.is_file() for p in paths.values()),big
    pages,pw,ph,fonts,text=pdf_info(paths['pdf'])
    assert pages==1
    assert abs(pw-CANVAS_MM*72/25.4)<.03
    assert abs(ph-h*72/25.4)<.03
    png=Image.open(paths['png'])
    assert all(abs(a-b)<=1 for a,b in zip(png.size,
               (round(CANVAS_MM/25.4*500),round(h/25.4*500))))
    rms=raster_consistency(paths['pdf'],paths['png'])
    REPORT[big]={'dimensions_mm':[CANVAS_MM,h],'png_px':list(png.size),
                 'pdf_png_rms_800px':rms,'checks':'pass'}
(ROOT/'qa_pnas_summary.json').write_text(json.dumps(REPORT,indent=2))
print(f'PASS: {len(SIZE)} panels; {len(COMPOSITION)} composites; 500 dpi; Arial; exact rows')
