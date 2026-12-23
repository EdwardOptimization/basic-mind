"""Build a double precision GPU reference from the locked controller for native comparisons."""
import runtime,ast,re
from pathlib import Path
class Promote(ast.NodeTransformer):
    def visit_Constant(self,node):
        if type(node.value)==float:return ast.Call(func=ast.Attribute(ast.Name('wp',ast.Load()),'float64',ast.Load()),args=[node],keywords=[])
        return node
def generate():
    s=Path('warp_brain.py').read_text().replace('state are float32','state are float64').replace('wp.float32','wp.float64').replace('wp.vec4','wp.vec4d').replace('wp.vec3','wp.vec3d')
    s=s.replace('dtype=float','dtype=wp.float64').replace('wp.zeros((1,1))','wp.zeros((1,1),dtype=wp.float64)').replace('gate(raw[70])]), "f"','gate(raw[70])]), "d"')
    a,b=s.index('@wp.func\n'),s.index('class Brain:')
    part=s[a:b].replace('float v=','double v=').replace('copysignf(log1pf(fabsf','copysign(log1p(fabs')
    part=re.sub(r'\bfloat\b','wp.float64',part)
    src=s[:a]+ast.unparse(ast.fix_missing_locations(Promote().visit(ast.parse(part))))+'\n'+s[b:]
    return src
if __name__=='__main__':Path('warp_reference.py').write_text(generate())
