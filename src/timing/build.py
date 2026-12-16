from pathlib import Path
import os,subprocess,sys
def compile_lib():
    here=Path(__file__).resolve().parent
    so=here/'kernel.so'
    source=here/'kernel.cpp'
    if not so.exists() or so.stat().st_mtime<source.stat().st_mtime:
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-fPIC','-fno-math-errno',
                        '-dynamiclib' if sys.platform=='darwin' else '-shared', str(source),'-o',str(so)],check=True)
    return so
if __name__=='__main__':print(compile_lib())
