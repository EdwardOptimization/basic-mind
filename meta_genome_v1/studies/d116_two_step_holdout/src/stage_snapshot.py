"""Copy import and quoted-include closure into a frozen replay directory.

Dynamic library build targets have to be passed explicitly. Existing files are only
accepted if their bytes coincide, to avoid silently replacing the tested program.
"""
import ast
from pathlib import Path
import re
import sys


def closure(folder,roots):
    queue=[folder/key for key in roots]
    found=set()
    while queue:
        path=queue.pop()
        if path in found:
            continue
        if not path.is_file() or path.parent.resolve()!=folder.resolve():
            raise RuntimeError(path)
        found.add(path)
        text=path.read_text()
        if path.suffix=='.py':
            for node in ast.walk(ast.parse(text)):
                names=[]
                if isinstance(node,ast.Import):
                    names=[alias.name for alias in node.names]
                elif isinstance(node,ast.ImportFrom):
                    names=[node.module]
                for name in names:
                    dep=folder/(name+'.py')
                    if dep.is_file():
                        queue.append(dep)
        elif path.suffix in ('.cu','.cc','.h'):
            queue.extend(folder/key for key in re.findall(r'^\s*#include\s+"([^"]+)"',text,re.M))
    return sorted(found)


def snapshot(target, roots):
    paths=closure(Path(__file__).resolve().parent,roots)
    target.mkdir(parents=True,exist_ok=True)
    for path in paths:
        dest=target/path.name
        if dest.is_file() and dest.read_bytes()!=path.read_bytes():
            raise ValueError(f'Frozen source mismatch {dest}')
    for path in paths:
        dest=target/path.name
        if not dest.is_file():
            with dest.open('xb') as fp:fp.write(path.read_bytes())
    print(len(paths),'dependency files verified in',target)

if __name__=='__main__':
    snapshot(Path(sys.argv[1]),sys.argv[2:])

