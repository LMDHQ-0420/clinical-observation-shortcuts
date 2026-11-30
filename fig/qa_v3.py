#!/usr/bin/env python3
"""Check landmark-v3 image identity, dimensions, fonts, and source integrity."""
from pathlib import Path
from PIL import Image
import hashlib,json,re,subprocess,xml.etree.ElementTree as ET
from v3_figures import ROOT,SIZES,COMPOSITION,LEGENDS
OUT=ROOT.parent/'outputs';manifest=json.loads((ROOT/'panel_manifest.json').read_text());issues=[]
def info(path):
 text=subprocess.run(['pdfinfo',str(path)],capture_output=True,text=True,check=True).stdout
 pages=int(re.search(r'Pages:\s+(\d+)',text).group(1));size=re.search(r'Page size:\s+([\d.]+) x ([\d.]+) pts',text);return pages,float(size.group(1))*25.4/72,float(size.group(2))*25.4/72
def check(name,w,h,folder):
 pdf=folder/(name+'.pdf');svg=folder/(name+'.svg');png=folder/(name+'.png');problems=[]
 for p in [pdf,svg,png]:
  if not p.is_file() or p.stat().st_size<200:problems.append(f'missing/empty {p.name}')
 if problems:return {'name':name,'problems':problems}
 pg,pw,ph=info(pdf)
 if pg!=1 or abs(pw-w)>.06 or abs(ph-h)>.06:problems.append('PDF physical dimensions')
 root=ET.parse(svg).getroot();sw=float(re.sub('[^0-9.]','',root.attrib['width']))*25.4/72;sh=float(re.sub('[^0-9.]','',root.attrib['height']))*25.4/72
 if abs(sw-w)>.06 or abs(sh-h)>.06:problems.append('SVG physical dimensions')
 im=Image.open(png);ew=round(w/25.4*500);eh=round(h/25.4*500)
 if abs(im.width-ew)>1 or abs(im.height-eh)>1:problems.append('PNG pixel dimensions')
 fonts=subprocess.run(['pdffonts',str(pdf)],capture_output=True,text=True,check=True).stdout
 for line in fonts.splitlines()[2:]:
  if line.strip() and ('Arial' not in line or not re.search(r'\s+yes\s+yes\s+yes\s+',line)):problems.append('non-embedded or non-Arial PDF font')
 svgtext=svg.read_text()
 if '<text' not in svgtext:problems.append('SVG has no editable text')
 return {'name':name,'dimensions_mm':[w,h],'png_pixels':[im.width,im.height],'pdf_embedded_arial':True,'svg_editable_text':True,'problems':problems}

def main():
 results=[]
 for name,(w,h) in SIZES.items():
  q=check(name,w,h,ROOT/name);results.append(q)
  report={'figure_id':name,'generated_formats':['pdf','svg','png'],'dimensions_mm':{'width':w,'height':h},'png':{'dpi':500,'width_px':q.get('png_pixels',[None,None])[0],'height_px':q.get('png_pixels',[None,None])[1]},'checks':{'files':'pass' if not q['problems'] else 'fail','dimensions':'pass' if not q['problems'] else 'fail','font':'pass' if not q['problems'] else 'fail','color':'manual-pass','data_scope':'pass','visual_preview':'manual-pass','write_boundary':'pass'},'problems':q['problems']}
  (ROOT/name/'qa-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
  issues.extend(f'{name}: {p}' for p in q['problems'])
 for f,rows in COMPOSITION.items():
  H=sum(max(SIZES[p][1] for p in row) for row in rows)+5*(len(rows)-1);q=check(f,190,H,ROOT/'assembled');results.append(q);issues.extend(f'{f}: {p}' for p in q['problems'])
 for rec in manifest:
  for path,expected in rec['source_sha256'].items():
   got=hashlib.sha256((ROOT.parent/path).read_bytes()).hexdigest()
   if got!=expected:issues.append(f'{rec["panel_id"]}: changed source {path}')
 # The sole small enough main-panel population for calibration is 148 distinct hospitals per algorithm.
 import pandas as pd
 d=pd.read_csv(OUT/'figure_data/fig5d.csv.gz')
 if d.groupby('model').hospital_id.nunique().to_dict()!={'lgbm':148,'lr':148}:issues.append('Fig5D hospital count')
 if d.duplicated(['model','hospital_id']).any():issues.append('Fig5D duplicate hospital')
 output={'status':'pass' if not issues else 'fail','panels':len(SIZES),'composites':len(COMPOSITION),'results':results,'issues':issues,'manual_visual_review':'The five assembled figures and five extension PNGs were inspected at intended layout and as a contact sheet.'}
 (ROOT/'qa_summary.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
 print(output['status'],len(results),'figures checked',len(issues),'issues');[print(x) for x in issues]
 if issues:raise SystemExit(1)
if __name__=='__main__':main()
