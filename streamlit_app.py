import json, os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import joblib
import streamlit as st
import streamlit.components.v1 as components
from tensorflow import keras

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "model")

st.set_page_config(page_title="Activity Predictor", page_icon="🏃", layout="wide")

FIELDS = [
    ("duration", "Duration of the activity (seconds)", 1.0, 7200.0, 120.0),
    ("start_offset", "Start offset (seconds)", 0.0, 86400.0, 300.0),
    ("gap_before", "Gap before the activity (seconds)", 0.0, 86400.0, 0.0),
    ("gap_after", "Gap after the activity (seconds)", 0.0, 86400.0, 30.0),
]

# ------------------------------------------------------------------ styling
CSS = """
<style>
.stApp{
  background:
    radial-gradient(1100px 650px at 78% 35%, #142054 0%, transparent 70%),
    #0a1128;
}
[data-testid="stHeader"]{background:transparent}
h1{font-weight:800 !important; letter-spacing:-.01em}

/* glass slab with visible thickness and a slight 3D tilt */
[data-testid="stForm"]{
  background:rgba(16,26,62,.66);
  border:1px solid rgba(150,185,255,.22);
  border-radius:22px;
  padding:26px;
  backdrop-filter:blur(14px) saturate(130%);
  box-shadow:
    1px 1px 0 rgba(150,185,255,.25),
    3px 3px 0 rgba(12,20,50,.85),
    5px 5px 0 rgba(150,185,255,.10),
    0 40px 80px -20px rgba(0,0,0,.65);
  transform:perspective(1400px) rotateY(3deg) rotateX(1deg);
  transition:transform .3s ease-out;
}
[data-testid="stForm"]:hover{transform:perspective(1400px) rotateY(0deg) rotateX(0deg)}

/* pressable button with a hard bottom edge */
[data-testid="stFormSubmitButton"] button{
  border:0; border-radius:12px; padding:.6rem 1.6rem;
  font-weight:700; color:#06122e;
  background:linear-gradient(180deg,#ffc56e,#ffb347);
  box-shadow:0 5px 0 #b87414, 0 12px 24px rgba(255,179,71,.25);
  transform:translateY(0); transition:transform .08s, box-shadow .08s;
}
[data-testid="stFormSubmitButton"] button:hover{filter:brightness(1.06); color:#06122e}
[data-testid="stFormSubmitButton"] button:active{
  transform:translateY(4px);
  box-shadow:0 1px 0 #b87414, 0 4px 10px rgba(255,179,71,.2);
}

/* result card */
.kicker{color:#a3b4dc; font-weight:600; margin:18px 0 0}
.answer{
  font-size:clamp(2rem,4vw,2.8rem); font-weight:800; line-height:1.05;
  color:#ffb347; text-shadow:0 0 28px rgba(255,179,71,.35); margin:4px 0 8px;
}
.bars{list-style:none; margin:10px 0 0; padding:0; display:grid; gap:10px}
.bars li{display:grid; grid-template-columns:minmax(120px,38%) 1fr 64px; gap:12px; align-items:center; font-size:.95rem}
.bl{color:#a3b4dc}
.bars .top .bl{color:#eaf0ff; font-weight:600}
.bt{height:10px; border-radius:99px; background:rgba(150,185,255,.14); overflow:hidden}
.bf{display:block; height:100%; border-radius:99px; background:#5ad1e6; min-width:3px}
.bars .top .bf{background:#ffb347; box-shadow:0 0 12px rgba(255,179,71,.6)}
.bv{text-align:right; color:#a3b4dc; font-variant-numeric:tabular-nums}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ------------------------------------------------------------------ 3D scene
SCENE_HTML = """
<style>html,body{margin:0;overflow:hidden;background:transparent}canvas{display:block}</style>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
(function () {
  var layers = __LAYERS__, probs = __PROBS__, pred = __PRED__;
  var H = 440, W = window.innerWidth;
  var renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(W, H);
  document.body.appendChild(renderer.domElement);

  var scene = new THREE.Scene();
  var camera = new THREE.PerspectiveCamera(45, W / H, 0.1, 100);
  camera.position.set(0, 0, 17);
  var group = new THREE.Group();
  scene.add(group);

  var CYAN = new THREE.Color(0x5ad1e6), AMBER = new THREE.Color(0xffb347), DIM = new THREE.Color(0x6a9be0);
  var SPAN = 13, nodes = [];

  layers.forEach(function (n, li) {
    var x = -SPAN / 2 + (SPAN * li) / (layers.length - 1);
    var radius = n <= 1 ? 0 : Math.min(3.0, 0.55 + n * 0.1 + (n > 8 ? 0.7 : 0));
    var col = [];
    for (var i = 0; i < n; i++) {
      var a = (i / n) * Math.PI * 2 + li * 0.4;
      var pos = new THREE.Vector3(x, Math.sin(a) * radius, Math.cos(a) * radius);
      var size = (li === 0 || li === layers.length - 1) ? 0.2 : 0.13;
      var mat = new THREE.MeshBasicMaterial({ color: li === 0 ? CYAN.clone() : DIM.clone(), transparent: true, opacity: 0.95 });
      var mesh = new THREE.Mesh(new THREE.SphereGeometry(size, 16, 12), mat);
      mesh.position.copy(pos);
      group.add(mesh);
      col.push({ mesh: mesh, pos: pos });
    }
    nodes.push(col);
  });

  var verts = [];
  for (var l = 0; l < nodes.length - 1; l++)
    nodes[l].forEach(function (a) { nodes[l + 1].forEach(function (b) {
      verts.push(a.pos.x, a.pos.y, a.pos.z, b.pos.x, b.pos.y, b.pos.z);
    }); });
  var lineGeo = new THREE.BufferGeometry();
  lineGeo.setAttribute("position", new THREE.Float32BufferAttribute(verts, 3));
  group.add(new THREE.LineSegments(lineGeo,
    new THREE.LineBasicMaterial({ color: 0x78acf0, transparent: true, opacity: 0.17 })));

  var out = nodes[nodes.length - 1];
  if (probs.length === out.length) {
    out.forEach(function (n, i) {
      var p = probs[i], isPred = i === pred;
      n.mesh.scale.setScalar(isPred ? Math.max(1.9, 0.8 + p * 3.2) : 0.8 + p * 3.2);
      n.mesh.material.color.copy(isPred ? AMBER : CYAN.clone().lerp(DIM, 1 - Math.min(1, p * 4)));
      n.mesh.material.opacity = isPred ? 1 : 0.45 + Math.min(0.4, p * 2);
    });
  }

  function dotTexture() {
    var c = document.createElement("canvas"); c.width = c.height = 64;
    var g = c.getContext("2d"), r = g.createRadialGradient(32, 32, 0, 32, 32, 32);
    r.addColorStop(0, "rgba(255,255,255,1)"); r.addColorStop(0.5, "rgba(255,255,255,0.6)"); r.addColorStop(1, "rgba(255,255,255,0)");
    g.fillStyle = r; g.fillRect(0, 0, 64, 64);
    return new THREE.CanvasTexture(c);
  }
  var PULSES = 46, pulses = [];
  var pGeo = new THREE.BufferGeometry(), pPos = new Float32Array(PULSES * 3);
  pGeo.setAttribute("position", new THREE.BufferAttribute(pPos, 3));
  group.add(new THREE.Points(pGeo, new THREE.PointsMaterial({
    color: 0xbfefff, size: 0.28, map: dotTexture(), transparent: true, depthWrite: false,
    blending: THREE.AdditiveBlending })));

  function pick(li) {
    var last = li === nodes.length - 1;
    if (last && pred >= 0 && Math.random() < 0.8) return nodes[li][pred];
    return nodes[li][Math.floor(Math.random() * nodes[li].length)];
  }
  function reset(p) {
    p.layer = Math.floor(Math.random() * (nodes.length - 1));
    p.t = Math.random();
    p.speed = 0.25 + Math.random() * 0.35;
    p.a = nodes[p.layer][Math.floor(Math.random() * nodes[p.layer].length)];
    p.b = pick(p.layer + 1);
    return p;
  }
  for (var k = 0; k < PULSES; k++) pulses.push(reset({}));

  var mx = 0, my = 0;
  window.addEventListener("pointermove", function (e) {
    mx = (e.clientX / window.innerWidth - 0.5) * 2;
    my = (e.clientY / H - 0.5) * 2;
  });
  function fit() {
    W = window.innerWidth;
    renderer.setSize(W, H);
    camera.aspect = W / H; camera.updateProjectionMatrix();
    group.scale.setScalar(Math.min(1, (camera.aspect * 14.1) / 15.5));
  }
  window.addEventListener("resize", fit); fit();

  var clock = new THREE.Clock();
  (function frame() {
    var t = clock.getElapsedTime();
    group.rotation.y = Math.sin(t * 0.18) * 0.26 + mx * 0.25;
    group.rotation.x = Math.sin(t * 0.13) * 0.1 + my * 0.15;
    for (var i = 0; i < pulses.length; i++) {
      var p = pulses[i]; p.t += p.speed * 0.016;
      if (p.t >= 1) {
        var nl = p.layer + 1;
        if (nl >= nodes.length - 1) reset(p);
        else { p.layer = nl; p.a = p.b; p.b = pick(nl + 1); p.t = 0; }
      }
      var A = p.a.pos, B = p.b.pos;
      pPos[i * 3] = A.x + (B.x - A.x) * p.t;
      pPos[i * 3 + 1] = A.y + (B.y - A.y) * p.t;
      pPos[i * 3 + 2] = A.z + (B.z - A.z) * p.t;
    }
    pGeo.attributes.position.needsUpdate = true;
    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  })();
})();
</script>
"""


def scene_html(layers, probs=None, pred=-1):
    return (
        SCENE_HTML
        .replace("__LAYERS__", json.dumps(layers))
        .replace("__PROBS__", json.dumps(probs or []))
        .replace("__PRED__", str(pred))
    )


# ------------------------------------------------------------------ model
@st.cache_resource
def load_artifacts():
    model = keras.models.load_model(os.path.join(MODEL_DIR, "ann_model.keras"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
    classes = json.load(open(os.path.join(MODEL_DIR, "classes.json")))
    meta = json.load(open(os.path.join(MODEL_DIR, "meta.json")))
    return model, scaler, classes, meta


model, scaler, classes, meta = load_artifacts()
assert [f[0] for f in FIELDS] == meta["features"], "Feature order differs from training"
LAYERS = [len(meta["features"])] + [l.units for l in model.layers if hasattr(l, "units")]

# ------------------------------------------------------------------ page
st.title("Which activity is this?")
st.write(
    "Enter the timing of one recorded activity. A neural network trained on "
    "annotated activity data predicts what the person was doing."
)
if meta.get("test_accuracy") is not None:
    st.caption(
        f"The 3D model is the real network: {LAYERS[0]} inputs, "
        f"{' and '.join(map(str, LAYERS[1:-1]))} hidden neurons, {LAYERS[-1]} outputs. "
        f"Test accuracy: {meta['test_accuracy'] * 100:.1f}%."
    )

left, right = st.columns([1, 1], gap="large")

with left:
    with st.form("predict_form"):
        values = []
        for name, label, lo, hi, default in FIELDS:
            values.append(st.number_input(label, min_value=lo, max_value=hi, value=default, step=1.0))
        submitted = st.form_submit_button("Predict activity")

    probs_list, pred_idx = None, -1
    if submitted:
        x = np.array([values], dtype="float32")
        probs = model.predict(scaler.transform(x), verbose=0)[0]
        order = np.argsort(probs)[::-1]
        pred_idx = int(order[0])
        probs_list = [round(float(p), 4) for p in probs]

        rows = "".join(
            '<li class="{}"><span class="bl">{}</span><span class="bt"><span class="bf" '
            'style="width:{}%"></span></span><span class="bv">{}%</span></li>'.format(
                "top" if k == 0 else "", classes[i],
                round(float(probs[i]) * 100, 2), round(float(probs[i]) * 100, 2))
            for k, i in enumerate(order[:5])
        )
        st.markdown(
            f'<p class="kicker">The network predicts</p>'
            f'<p class="answer">{classes[pred_idx]}</p>'
            f'<p class="kicker">Confidence: {probs[pred_idx] * 100:.2f}%. '
            f'The glowing neuron on the right is this answer.</p>'
            f'<ul class="bars">{rows}</ul>',
            unsafe_allow_html=True,
        )

with right:
    components.html(scene_html(LAYERS, probs_list, pred_idx), height=450)
