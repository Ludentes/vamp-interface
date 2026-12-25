"""Cut each long phone screenshot into columns so the text stays readable. usage: contact.py outdir"""
import sys,glob,os
from PIL import Image
for f in sorted(glob.glob('playground/test-results/screens/real-*.png')):
    n=os.path.basename(f)[5:-4]
    if n.startswith(('home','dominant','syncopation')): continue
    im=Image.open(f).convert('RGB'); w,h=im.size
    cols=3 if w==360 else 2
    if w==1280: im=im.crop((200,0,1080,h)); w=880
    s=-(-h//cols)+20
    out=Image.new('RGB',((w+16)*cols,s),'red')
    for c in range(cols): out.paste(im.crop((0,c*(s-20),w,min(h,c*(s-20)+s))),(c*(w+16),0))
    out.save(f'{sys.argv[1]}/{n}.png')
