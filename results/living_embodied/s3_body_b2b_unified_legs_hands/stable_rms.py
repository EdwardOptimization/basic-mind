from pathlib import Path
file=Path('.cache/body.hpp')
s=file.read_text()
term='return acc>0?x/std::sqrt(acc/R(t)):0;'
assert s.count(term)==1
file.write_text(s.replace(term,'''if(acc>0 && acc/R(t)==0)return (x/std::sqrt(acc))*std::sqrt(R(t));
 return acc>0?x/std::sqrt(acc/R(t)):0;'''))
