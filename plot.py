import csv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from experiment import TIMES

image = Image.new('RGB', (1460, 940), 'white')
draw = ImageDraw.Draw(image)


def label(x, y, text, size=20, color='#142b43', anchor='lm'):
    draw.text((x, y), text, font=ImageFont.load_default(size=size), fill=color, anchor=anchor)


label(42, 42, "Heat equation   /   Recovery of two Fourier modes", 34)
styles = [('uniform','#bf4d19'), ('early','#007d80'), ('FTCS','#6f53b8'), ('exact','#15253d')]
for index, (name, color) in enumerate(styles):
    label(45+index*150, 93, name, 22, color)
label(665, 93, "Thin lines show individual seeds. Thick lines show medians.", 20)
for column, steps in enumerate([100, 1800]):
    with open(f'results_{steps}.csv') as file:
        rows = list(csv.DictReader(file))
    for row, mode in enumerate([1, 6]):
        x0, y0 = 96 + 712*column, 190 + 390*row
        limit = 1.1 if mode == 1 else .56
        label(x0, y0-42, f'Mode {mode}     /     {steps:,} steps', 24)
        # Log-like scaling with a finite origin keeps early times visible.
        xs = x0 + 590*np.log1p(TIMES/.0005)/np.log1p(.1/.0005)
        for tick in range(5):
            y = y0 + 260 - tick*65
            draw.line((x0,y,x0+590,y),fill='#dce5ed')
            label(x0-10,y,f'{limit*tick/4:.2f}',16,anchor='rm')
        for idx in [0, 2, 4, 6, 8]:
            label(xs[idx], y0+285, f'{TIMES[idx]:g}',17,anchor='mm')

        def curve(values, color, width):
            ys = y0 + 260*(1-values/limit)
            draw.line(list(zip(xs.tolist(),ys.tolist())),fill=color,width=width)

        for name, color in styles:
            if name == 'exact':
                curve((1 if mode == 1 else .5)*np.exp(-(np.pi*mode)**2*TIMES),color,2)
                continue
            series = np.array([float(r[f'a{mode}']) for r in rows if r['method']==name]).reshape(-1,len(TIMES))
            if name != 'FTCS':
                for values in series:
                    curve(values,color,1)
            curve(np.median(series,axis=0),color,7 if name=='uniform' else 5 if name=='early' else 3)
label(42,915,'Horizontal axis: time on a log(1 + t / 0.0005) scale. Vertical axis: amplitude. Overlapping lines indicate close agreement.',18)
image.save('modes.png')
