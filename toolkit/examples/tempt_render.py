import sys; sys.argv=["x","n"]; exec(open("tempt.py").read().split('if __name__=="__main__":\n')[0])
from concurrent.futures import ProcessPoolExecutor
def f(i): return frame(i/FPS).tobytes()
if __name__=="__main__":
    out=OUT+".mp4"; p=subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r",str(FPS),"-i","-","-i","tempt.wav","-map","0:v","-map","1:a","-shortest","-c:v","libx264","-preset","medium","-qp","6","-pix_fmt","yuv420p","-x264-params","ipratio=1.0:pbratio=1.0:keyint=360:mbtree=0:aq-mode=0","-color_primaries","bt709","-color_trc","bt709","-colorspace","bt709","-vf","scale=out_color_matrix=bt709","-c:a","aac","-b:a","192k","-movflags","+faststart","t.mp4"],stdin=subprocess.PIPE)
    with ProcessPoolExecutor(2) as ex:
        for b in ex.map(f,range(360),chunksize=6): p.stdin.write(b)
    p.stdin.close(); assert p.wait()==0; os.replace("t.mp4",out)
