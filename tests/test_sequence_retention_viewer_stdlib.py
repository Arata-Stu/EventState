"""Portable retention-viewer schema/JS checks; real browser rendering is separate."""

from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import subprocess
import unittest

ROOT=Path(__file__).resolve().parents[1]
TEMPLATE=ROOT/"tools/templates/sequence_retention_review.html"
CONDITIONS=("E1_b12_skip_seq16","E1_b12_skip_seq32")
MODES=("z","h_keep","h_onset_reset")
METRICS=("mIoU","car_IoU","car_recall","car_to_road_fraction")


class Document(HTMLParser):
    def __init__(self,text):
        super().__init__()
        self.ids=[];self.scripts=[];self.script=None
        self.feed(text)
    def handle_starttag(self,tag,attrs):
        values=dict(attrs)
        if "id" in values:self.ids.append(values["id"])
        if tag=="script":self.script=[values,""]
    def handle_data(self,text):
        if self.script is not None:self.script[1]+=text
    def handle_endtag(self,tag):
        if tag=="script" and self.script is not None:
            self.scripts.append(self.script);self.script=None


def fixture():
    keys=[condition+"_"+mode for condition in CONDITIONS for mode in MODES]
    video=dict(dataset="m3ed",task="semantic",sequence="ucity",src="ucity.mp4",frames_csv="frames.csv",
        duration_seconds=3,timestamps_us=[1000000,2000000,3000000],rates_hz=[2e6,1e6,2e6],
        event_counts=[80000,40000,80000],window_us=[40000]*3,onset_seconds=1,low_end_seconds=2,
        metrics_json="metrics.json",prediction_archive="predictions.h5",
        diagnostics={metric:{key:[.2,None,.4] for key in keys} for metric in METRICS})
    return dict(title="T16/T32 自然低活動",conditions=list(CONDITIONS),videos=[video])


class ViewerTests(unittest.TestCase):
    def setUp(self):
        self.text=TEMPLATE.read_text()
        self.document=Document(self.text)
        self.scripts=[text for attrs,text in self.document.scripts if attrs.get("type")!="application/json"]

    def test_keeps_offline_player_activity_plot_and_adds_quality_schema_once(self):
        self.assertEqual(len(self.document.ids),len(set(self.document.ids)))
        for name in ("review-data","player","plot","chart","playhead","dataset","task","sequence",
                     "quality-plot","quality-chart","quality-playhead","quality-metric","quality-legend",
                     "metrics-json","prediction-archive","onset-elapsed"):
            self.assertIn(name,self.document.ids)
        self.assertEqual(self.text.count("__REVIEW_DATA__"),1)
        self.assertNotIn("fetch(",self.text)
        for metric in METRICS:self.assertIn('value="'+metric+'"',self.text)
        for condition in CONDITIONS:
            for mode in MODES:self.assertIn('key: "'+condition+'_'+mode+'"',self.text)
        self.assertIn("同一物体の追跡や保持時間の評価ではありません",self.text)
        self.assertIn("分母ゼロは線を切ります",self.text)
        self.assertIn("GTのある時刻を点で示し",self.text)

    def test_initial_selection_uses_guarded_hooks_and_extension_draws_after_loading(self):
        self.assertIn('typeof window.retentionCursor === "function"',self.scripts[0])
        self.assertIn('typeof window.retentionDraw === "function"',self.scripts[0])
        self.assertIn("selectDataset();",self.scripts[0])
        self.assertTrue(self.scripts[1].rstrip().endswith("window.retentionDraw();"))
        self.assertIn("if (value === null) { connected = false; continue; }",self.scripts[1])
        self.assertIn("value < 0 || value > 1",self.scripts[1])

    @unittest.skipUnless(shutil.which("node"),"Node unavailable; JS syntax checked separately")
    def test_javascript_syntax_with_node_and_no_dependencies(self):
        result=subprocess.run([shutil.which("node"),"--check"],input="\n;\n".join(self.scripts),
                              text=True,capture_output=True,cwd=ROOT)
        self.assertEqual(result.returncode,0,result.stderr)

    @unittest.skipUnless(shutil.which("node"),"Node unavailable; DOM-stub contract checked separately")
    def test_shared_seek_missing_segments_and_initial_script_order_with_dom_stub(self):
        # This checks JS contracts and command calls, not browser layout/media decoding.
        harness=r'''
const vm=require("vm"), assert=require("assert");
const payload=JSON.parse(process.argv[1]), ids=JSON.parse(process.argv[2]), scripts=JSON.parse(process.argv[3]);
class Element {
  constructor(id="") {this.id=id;this.attrs={};this.listeners={};this.children=[];this.hidden=false;
    this.style={};this.clientWidth=640;this.clientHeight=200;this.currentTime=0;this.paused=true;this.readyState=1;}
  setAttribute(k,v){this.attrs[k]=v;} removeAttribute(k){delete this.attrs[k];}
  addEventListener(k,v){(this.listeners[k]??=[]).push(v);}
  append(...values){this.children.push(...values);} replaceChildren(...values){this.children=values;}
  focus(){} setPointerCapture(id){this.capture=id;} hasPointerCapture(id){return this.capture===id;}
  releasePointerCapture(){this.capture=null;} pause(){this.paused=true;}
  play(){this.paused=false;return Promise.resolve();} getBoundingClientRect(){return {left:0};}
  getContext(){return this.ctx??=new Context();}
}
class Context {
  constructor(){this.paths=[];this.rectangles=[];this.path=[];this.points=[];}
  scale(){} save(){} restore(){} setLineDash(){} fillText(){}
  beginPath(){this.path=[];} moveTo(...v){this.path.push(["move",...v]);} lineTo(...v){this.path.push(["line",...v]);}
  stroke(){this.paths.push({color:this.strokeStyle,path:this.path});}
  fillRect(...v){this.rectangles.push(v);}
  arc(...v){this.points.push(v);} fill(){}
}
const elements=Object.fromEntries(ids.map(id=>[id,new Element(id)]));
elements["review-data"].textContent=JSON.stringify(payload);elements["quality-metric"].value="car_IoU";
const document={getElementById:id=>elements[id],querySelector:()=>new Element(),
  createElement:()=>new Element(),createTextNode:value=>value,
  createElementNS:(uri)=>{const value=new Element();value.namespaceURI=uri;return value;}};
const context={document,Intl,console,Option:function(label,value){this.label=label;this.value=value;},
  ResizeObserver:class{observe(){}},devicePixelRatio:1};context.window=context;
vm.createContext(context);scripts.forEach(script=>vm.runInContext(script,context));
assert.equal(elements["quality-legend"].children.length,6);
assert.equal(elements["player"].src,"ucity.mp4");
assert.equal(elements["metrics-json"].href,"metrics.json");
assert.equal(elements["prediction-archive"].href,"predictions.h5");
assert.equal(elements["quality-error"].hidden,true);
const qualityContext=elements["quality-chart"].ctx;
const zPath=qualityContext.paths.filter(path=>path.color==="#85b4ca").at(-1).path;
assert.equal(zPath.filter(command=>command[0]==="move").length,2);
assert.equal(zPath.filter(command=>command[0]==="line").length,0);
assert.ok(qualityContext.points.length>=12);
assert.ok(qualityContext.rectangles.length>0);assert.ok(elements.chart.ctx.rectangles.length>0);
const keyboard=elements["quality-plot"].listeners.keydown[0];
keyboard({key:"End",preventDefault(){}});assert.equal(elements.player.currentTime,2);
assert.equal(elements["onset-elapsed"].textContent,"低活動開始から 1.000 秒");
keyboard({key:"Home",preventDefault(){}});assert.equal(elements.player.currentTime,0);
keyboard({key:"ArrowRight",preventDefault(){}});assert.equal(elements.player.currentTime,1);
assert.equal(elements["onset-elapsed"].textContent,"低活動開始から 0.000 秒");
elements["quality-plot"].listeners.pointerdown[0]({button:0,pointerId:7,clientX:640});
assert.equal(elements.player.currentTime,2);
elements["quality-plot"].listeners.pointerup[0]({pointerId:7});
elements["quality-metric"].value="car_to_road_fraction";
elements["quality-metric"].listeners.change[0]();
vm.runInContext("current.diagnostics={};renderGraph();",context);
assert.equal(elements["quality-error"].hidden,false);
assert.ok(elements.frame.textContent.includes("3 / 3"));
console.log("Viewer schema/seek/gap contracts OK");
'''
        result=subprocess.run([shutil.which("node"),"-e",harness,json.dumps(fixture()),
            json.dumps(self.document.ids),json.dumps(self.scripts)],text=True,capture_output=True,cwd=ROOT)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn("contracts OK",result.stdout)


if __name__=="__main__":unittest.main()
