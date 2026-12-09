"""Portable signed-attribution viewer contracts; no Torch or server dependencies."""
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "tools/templates/sequence_branch_attribution.html"
CONDITIONS = ("E1_b12_skip_seq16", "E1_b12_skip_seq32")
STATES = ("keep", "onset_reset")
REGIONS = ("all_valid", "gt_car", "roi_valid", "roi_car")
TERMS = ("z", "memory", "bias", "total_fp32", "rounding", "amp", "actual")


class Document(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.ids, self.scripts, self.script = [], [], None
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if "id" in values:
            self.ids.append(values["id"])
        if tag == "script":
            self.script = [values, ""]

    def handle_data(self, text):
        if self.script is not None:
            self.script[1] += text

    def handle_endtag(self, tag):
        if tag == "script" and self.script is not None:
            self.scripts.append(self.script)
            self.script = None


def fixture():
    keys = [condition + "_" + state for condition in CONDITIONS for state in STATES]
    diagnostics = {region: {term: {key: [-2., None, 3.] for key in keys} for term in TERMS}
                   for region in REGIONS}
    supports = {region: {key: [32, 0, 20] for key in keys} for region in REGIONS}
    video = dict(dataset="m3ed", task="semantic", sequence="ucity", src="ucity.mp4",
                 frames_csv="frames.csv", metrics_json="metrics.json", attribution_archive="attribution.h5",
                 duration_seconds=3., timestamps_us=[1000000, 2000000, 3000000], rates_hz=[2e6, 1e6, 2e6],
                 event_counts=[80000, 40000, 80000], window_us=[40000] * 3,
                 onset_seconds=1., low_end_seconds=2., diagnostics=diagnostics, diagnostic_supports=supports)
    return dict(title="同じh用headの枝寄与", conditions=list(CONDITIONS), videos=[video])


class BranchViewerTests(unittest.TestCase):
    def setUp(self):
        self.text = TEMPLATE.read_text()
        self.document = Document(self.text)
        self.scripts = [body for attrs, body in self.document.scripts if attrs.get("type") != "application/json"]

    def test_offline_schema_labels_and_signed_terms(self):
        self.assertEqual(len(self.document.ids), len(set(self.document.ids)))
        for name in ("review-data", "player", "plot", "chart", "playhead", "quality-plot", "quality-chart",
                     "quality-playhead", "branch-region", "branch-condition", "branch-state", "branch-support",
                     "branch-caption", "metrics-json", "attribution-archive", "onset-elapsed"):
            self.assertIn(name, self.document.ids)
        self.assertEqual(self.text.count("__REVIEW_DATA__"), 1)
        self.assertNotIn("fetch(", self.text)
        for name in (*CONDITIONS, *STATES, *REGIONS):
            self.assertIn('value="' + name + '"', self.text)
        for term in TERMS:
            self.assertIn('key: "' + term + '"', self.text)
        for text in ("同じh用head", "E1 Encoder＋LSTM（h蒸留）", "確率ではありません", "分母ゼロはNA",
                     "純粋な過去だけの寄与ではありません", "画像座標", "内部h/c"):
            self.assertIn(text, self.text)

    def test_guards_initial_script_order_and_stale_seek_events(self):
        self.assertIn('typeof window.retentionCursor === "function"', self.scripts[0])
        self.assertIn('typeof window.retentionDraw === "function"', self.scripts[0])
        self.assertIn('else if (pendingFrame === null)', self.scripts[0])
        self.assertTrue(self.scripts[1].rstrip().endswith("window.retentionDraw();"))
        self.assertIn('if (value === null) { connected = false; continue; }', self.scripts[1])
        self.assertNotIn("value < 0 || value > 1", self.scripts[1])
        self.assertIn('tick === 0 ? "#d4dfd9"', self.scripts[1])

    @unittest.skipUnless(shutil.which("node"), "Node unavailable")
    def test_javascript_syntax(self):
        result = subprocess.run([shutil.which("node"), "--check"], input="\n;\n".join(self.scripts),
                                text=True, capture_output=True, cwd=ROOT)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node unavailable")
    def test_signed_data_zero_support_components_seek_and_selectors(self):
        harness = r'''
const vm=require("vm"), assert=require("assert");
const payload=JSON.parse(process.argv[1]), ids=JSON.parse(process.argv[2]), scripts=JSON.parse(process.argv[3]);
const elements={};
class Element {
  constructor(id="") {this.id=id;this.attrs={};this.listeners={};this.children=[];this.hidden=false;this.checked=false;
    this.style={};this.clientWidth=640;this.clientHeight=220;this.currentTime=0;this.paused=true;this.readyState=1;}
  set id(value){this._id=value;if(value)elements[value]=this;} get id(){return this._id;}
  setAttribute(k,v){this.attrs[k]=v;} removeAttribute(k){delete this.attrs[k];}
  addEventListener(k,v){(this.listeners[k]??=[]).push(v);} append(...v){this.children.push(...v);}
  replaceChildren(...v){this.children=v;} focus(){} setPointerCapture(id){this.capture=id;}
  hasPointerCapture(id){return this.capture===id;} releasePointerCapture(){this.capture=null;}
  pause(){this.paused=true;} play(){this.paused=false;return Promise.resolve();}
  getBoundingClientRect(){return {left:0};} getContext(){return this.ctx??=new Context();}
}
class Context {
  constructor(){this.paths=[];this.rectangles=[];this.path=[];this.points=[];this.texts=[];}
  scale(){} save(){} restore(){} setLineDash(){} fillText(...v){this.texts.push(v);}
  beginPath(){this.path=[];} moveTo(...v){this.path.push(["move",...v]);} lineTo(...v){this.path.push(["line",...v]);}
  stroke(){this.paths.push({color:this.strokeStyle,path:this.path});} fillRect(...v){this.rectangles.push(v);}
  arc(...v){this.points.push(v);} fill(){}
}
ids.forEach(id=>new Element(id));elements["review-data"].textContent=JSON.stringify(payload);
elements["branch-condition"].value="E1_b12_skip_seq16";elements["branch-state"].value="keep";
elements["branch-region"].value="gt_car";
const document={getElementById:id=>elements[id],querySelector:()=>new Element(),createElement:()=>new Element(),
  createTextNode:value=>value,createElementNS:uri=>{const v=new Element();v.namespaceURI=uri;return v;}};
const context={document,Intl,console,Option:function(label,value){this.label=label;this.value=value;},
  ResizeObserver:class{observe(){}},devicePixelRatio:1};context.window=context;
vm.createContext(context);scripts.forEach(script=>vm.runInContext(script,context));
assert.equal(elements["quality-legend"].children.length,7);
assert.equal(elements["player"].src,"ucity.mp4");assert.equal(elements["metrics-json"].href,"metrics.json");
assert.equal(elements["attribution-archive"].href,"attribution.h5");assert.equal(elements["quality-error"].hidden,true);
assert.equal(elements["branch-support"].textContent,"分母 N = 32 画素");
assert.equal(elements["branch-value-z"].textContent,"-2.0000");
const graph=elements["quality-chart"].ctx;
const zPath=graph.paths.filter(p=>p.color==="#83c7f0").at(-1).path;
assert.equal(zPath.filter(p=>p[0]==="move").length,2);assert.equal(zPath.filter(p=>p[0]==="line").length,0);
assert.ok(graph.paths.some(p=>p.color==="#d4dfd9"));assert.ok(graph.points.length>=8);
assert.ok(graph.texts.some(v=>String(v[0]).startsWith("-")));
assert.ok(graph.texts.some(v=>String(v[0]).startsWith("+")));
const keyboard=elements["quality-plot"].listeners.keydown[0];keyboard({key:"End",preventDefault(){}});
assert.equal(elements.player.currentTime,2);assert.equal(elements["branch-value-z"].textContent,"+3.0000");
assert.equal(elements["onset-elapsed"].textContent,"低活動開始から 1.000 秒");
keyboard({key:"Home",preventDefault(){}});keyboard({key:"ArrowRight",preventDefault(){}});
assert.equal(elements.player.currentTime,1);assert.equal(elements["branch-value-z"].textContent,"NA");
assert.ok(elements["branch-support"].textContent.includes("N = 0"));
// A seek completion for an old target must not clear the newer pending frame.
elements.player.currentTime=0;elements.player.listeners.seeked[0]();
assert.equal(vm.runInContext("pendingFrame",context),1);
elements["quality-plot"].listeners.pointerdown[0]({button:0,pointerId:7,clientX:640});
elements["quality-plot"].listeners.pointerup[0]({pointerId:7});assert.equal(elements.player.currentTime,2);
// Correction terms can be shown, using the same signed scale and clock.
elements["branch-term-amp"].checked=true;elements["branch-term-amp"].listeners.change[0]();
assert.ok(graph.paths.some(p=>p.color==="#dfd479"));
elements["branch-condition"].value="E1_b12_skip_seq32";
elements["branch-state"].value="onset_reset";elements["branch-state"].listeners.change[0]();
assert.ok(elements["branch-caption"].textContent.includes("E1_b12_skip_seq32"));
assert.ok(elements["branch-caption"].textContent.includes("1回reset"));assert.equal(elements.player.src,"ucity.mp4");
elements["branch-region"].value="roi_car";elements["branch-region"].listeners.change[0]();
assert.equal(elements["quality-error"].hidden,true);
vm.runInContext('current.diagnostics.roi_car.z.E1_b12_skip_seq32_onset_reset[0]=Infinity;retentionDraw();',context);
assert.equal(elements["quality-error"].hidden,false);
vm.runInContext('current.diagnostics={};retentionDraw();',context);assert.equal(elements["quality-error"].hidden,false);
console.log("Signed contribution, support, selector and native seek contracts OK");
'''
        result = subprocess.run([shutil.which("node"), "-e", harness, json.dumps(fixture()),
                                 json.dumps(self.document.ids), json.dumps(self.scripts)],
                                text=True, capture_output=True, cwd=ROOT)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("contracts OK", result.stdout)


if __name__ == "__main__":
    unittest.main()
