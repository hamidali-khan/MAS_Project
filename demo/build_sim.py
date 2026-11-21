"""Inline src/engine.js into src/sim.html -> verification_game_simulator.html (one self-contained offline file).
Usage: python demo/build_sim.py [--test]   (--test also writes a copy that records JS errors in <body data-err>)"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
html = open(os.path.join(HERE, "src", "sim.html"), encoding="utf-8").read()
eng = open(os.path.join(HERE, "src", "engine.js"), encoding="utf-8").read()
assert html.count("<script>/*ENGINE*/</script>") == 1
out = html.replace("<script>/*ENGINE*/</script>", "<script>\n" + eng + "\n</script>")
open(os.path.join(HERE, "verification_game_simulator.html"), "w", encoding="utf-8").write(out)
if "--test" in sys.argv:
    trap = ("<script>window.addEventListener('error',e=>document.documentElement.setAttribute('data-err',e.message+' @'+e.lineno+':'+e.colno));"
            "addEventListener('load',()=>{const a=new URLSearchParams(location.search).get('auto');const c=id=>document.getElementById(id).click();"
            "if(a==='n')c('trainN');if(a==='rl')c('trainR');if(a==='play'){c('play1000');c('play1');}});</script>")
    open(os.path.join(HERE, "src", "_test.html"), "w", encoding="utf-8").write(out.replace("<head>", "<head>" + trap, 1))
print("ok", len(out))
