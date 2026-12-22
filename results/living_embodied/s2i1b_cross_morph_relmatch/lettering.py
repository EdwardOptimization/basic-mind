"""Small original stroke alphabet for the figure. Does not require a CJK font."""
from matplotlib.lines import Line2D
import numpy as np

# Consecutive hex pairs encode x,y positions on a square 16-point design grid.
glyphs={
    '跨':'1252552522 353c 282c 3959 1d5b 73e3 a193857667 b3c5e7 86c6 78e8 998adacdad9c',
    '形':'1272 1777 32392c1e 626e d294 e698 eaad8e',
    '态':'24d4 8174563819 8496b8e9 78a9 3a1d 5a5c6dbdcb 8a9b c9ec',
    '与':'413747d7ccbe8d 44d4 19a9',
    '尺':'32c2c737 32392c1e 87aaccee',
    '度':'7182 33e3 33392c1e 46d6 7478b8b4 59c99c5d3e 6a9ccdde',
    '模':'1454 313e 352819 3659 63e3 8184 c1c4 65d5d96965 67d7 6beb a9ab9c7d5e bbcdee',
    '仿':'522618 343e 8193 54e4 8488795d 87d7ccbe9d',
    '误':'2143 16363c5a 72d2d57572 67d7 5aea a7a99b7d5e abcdde',
    '差':'4253 b2a3 34d4 46c6 28e8 8386745a2d 6aba 9a9d 4ded',
    '进':'2143 16363b1d 3b6ded 71786b5c b1bc 54d4 58e8',
    '化':'522618 343e 818b9dcdecea d48759',
    '曲':'242dddd4 24d4 28d8 616d a1ad',
    '线':'411646 53482959 1d5b 65d3 68e6 9197aacdeeed c9ab7c5d b2c3',
    '受':'c223 3446 6475 b5c3 1618 16e6e8 48b89b5d2e 49accdee',
    '伤':'513517 343e 816435 74e4 5898d8ccbe9e 969a7c5e',
    '修':'413417 343e 555c 916547 74d4 c49768 85a7e8 b889 ca9c7c dcad7e',
    '复':'513414 44e4 45c5c94945 47c7 694b2c 5aca9c6d3e 5a8cddee',
    '配':'1272 323629 525767 15757d2d25 2a7a 92d2d797 979cadddeb',
    '对':'1464583b1d 25586c 75e5 b1bd9e8d 879a',
    '效':'4153 1474 342617 5567 286c 665a3c1e a18768 94e4 c49a8c6e 89bcde',
    '应':'7182 33e3 33392c1e 4659 7588 c5b99c 4ded',
    '方':'7183 24e4 74796b4d2e 77c7bbad8d',
    '向':'7154 24d4ddbeac 242e 57a7aa5a57',
    '余':'81734516 8193b5e6 55b5 28d8 858d7e6d 5a3c2c aacc',
    '弦':'12525525 2529595c4e2d 91a3 64e4 9578a8 c6986cdd cadd',
    '相':'1555 313e 352818 3659 72d2dd7d72 76d6 79d9',
    '通':'2143 16363b1d 3b6ded 62d295 84a5 666c 66d6dcbd 68d8 6ada 969c',
    '过':'2143 16363b1d 3b6ded 55e5 b1bbac9b 7789',
    '率':'7182 23d3 735686 955999 8799 3446 1967 c4a6 b7e9 1beb 898e',
    '组':'411646 53492959 1d5c 727d 72c2cd 76c6 79c9 5ded',
    '四':'232ddddd 23d3dd 63664a 939899b9',
    '代':'513517 343e 56e4 81899bbdddeb b2c3',
}

def chinese(fig,x,y,label,size=13,colour='#162f44',weight=1.0):
    sx,sy=size/72/fig.get_size_inches()
    for j,c in enumerate(label):
        for stroke in glyphs[c].split():
            v=np.array([int(t,16) for t in stroke]).reshape(-1,2)/15
            fig.add_artist(Line2D(x+sx*(1.065*j+v[:,0]),y+sy*(.5-v[:,1]),
                lw=.063*size*weight,color=colour,solid_capstyle='round',
                solid_joinstyle='round',transform=fig.transFigure))
if __name__=='__main__':
    import matplotlib.pyplot as plt
    fig=plt.figure(figsize=(10,3))
    for k,t in enumerate(['跨形态与跨尺度模仿','尺度误差进化曲线受伤与修复','配对效应方向余弦相对通过率四组代']):
        chinese(fig,.04,.84-k*.32,t,38)
    fig.savefig('tmp/glyphs.png',dpi=120)
