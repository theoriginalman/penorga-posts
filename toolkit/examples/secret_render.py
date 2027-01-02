from secret import *
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
def f(i): cv2.setNumThreads(1); return frame(i/FPS).tobytes()
if __name__=="__main__":
    d=np.abs(frame(0).astype(float)-frame(DUR-1e-6)).max(); print("loop",d); assert d<4
    out=sys.argv[1]; p=subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r",str(FPS),"-i","-","-i","secret.wav","-map","0:v","-map","1:a","-shortest","-c:v","libx264","-preset","medium","-qp",sys.argv[2] if len(sys.argv)>2 else "12","-pix_fmt","yuv420p","-x264-params","ipratio=1.0:pbratio=1.0:keyint=360:scenecut=0:mbtree=0:aq-mode=0","-color_primaries","bt709","-color_trc","bt709","-colorspace","bt709","-vf","scale=out_color_matrix=bt709","-c:a","aac","-b:a","192k","-movflags","+faststart","t.mp4"],stdin=subprocess.PIPE)
    with ProcessPoolExecutor(2,mp_context=multiprocessing.get_context("spawn")) as ex:
        for b in ex.map(f,range(360),chunksize=6): p.stdin.write(b)
    p.stdin.close(); assert p.wait()==0; os.replace("t.mp4",out)
