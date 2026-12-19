/* 3D view of the trained network. Layer sizes come from the real model (data-layers).
   idle   : slow drift, signals flowing left to right
   result : each output neuron scales with its probability; the predicted one glows amber */
(function () {
  "use strict";
  var body = document.body, canvas = document.getElementById("scene");
  if (!canvas || !window.THREE) { body.classList.add("no-webgl"); return; }

  var layers = JSON.parse(body.dataset.layers || "[4,32,16,10]");
  var mode = body.dataset.mode || "idle";
  var probs = JSON.parse(body.dataset.probs || "[]");
  var pred = parseInt(body.dataset.pred || "-1", 10);
  var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  var renderer;
  try { renderer = new THREE.WebGLRenderer({ canvas: canvas, antialias: true, alpha: true }); }
  catch (e) { body.classList.add("no-webgl"); return; }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

  var scene = new THREE.Scene();
  var camera = new THREE.PerspectiveCamera(45, 1, 0.1, 100);
  camera.position.set(0, 0, 17);
  var group = new THREE.Group();
  scene.add(group);

  var CYAN = new THREE.Color(0x5ad1e6), AMBER = new THREE.Color(0xffb347), DIM = new THREE.Color(0x6a9be0);
  var SPAN = 13;                         // total width of the network
  var nodes = [];                        // nodes[layer][i] = {mesh, pos}

  function glowTexture() {
    var c = document.createElement("canvas"); c.width = c.height = 128;
    var g = c.getContext("2d"), r = g.createRadialGradient(64, 64, 0, 64, 64, 64);
    r.addColorStop(0, "rgba(255,200,110,0.95)"); r.addColorStop(0.35, "rgba(255,179,71,0.35)"); r.addColorStop(1, "rgba(255,179,71,0)");
    g.fillStyle = r; g.fillRect(0, 0, 128, 128);
    return new THREE.CanvasTexture(c);
  }

  // ----- build nodes on rings (gives real depth when the group turns) -----
  layers.forEach(function (n, li) {
    var x = -SPAN / 2 + (SPAN * li) / (layers.length - 1);
    var radius = n <= 1 ? 0 : Math.min(3.0, 0.55 + n * 0.1 + (n > 8 ? 0.7 : 0));
    var col = [];
    for (var i = 0; i < n; i++) {
      var a = (i / n) * Math.PI * 2 + li * 0.4;
      var pos = new THREE.Vector3(x, Math.sin(a) * radius, Math.cos(a) * radius);
      var size = li === 0 || li === layers.length - 1 ? 0.2 : 0.13;
      var mat = new THREE.MeshBasicMaterial({ color: li === 0 ? CYAN.clone() : DIM.clone(), transparent: true, opacity: 0.95 });
      var mesh = new THREE.Mesh(new THREE.SphereGeometry(size, 16, 12), mat);
      mesh.position.copy(pos);
      mesh.userData.base = size;
      group.add(mesh);
      col.push({ mesh: mesh, pos: pos });
    }
    nodes.push(col);
  });

  // ----- connections between every pair of neurons in adjacent layers -----
  var verts = [];
  for (var l = 0; l < nodes.length - 1; l++)
    nodes[l].forEach(function (a) { nodes[l + 1].forEach(function (b) {
      verts.push(a.pos.x, a.pos.y, a.pos.z, b.pos.x, b.pos.y, b.pos.z);
    }); });
  var lineGeo = new THREE.BufferGeometry();
  lineGeo.setAttribute("position", new THREE.Float32BufferAttribute(verts, 3));
  group.add(new THREE.LineSegments(lineGeo, new THREE.LineBasicMaterial({ color: 0x78acf0, transparent: true, opacity: 0.17 })));

  // ----- result mode: size and colour the outputs by probability -----
  var outLayer = nodes[nodes.length - 1], halo = null;
  if (mode === "result" && probs.length === outLayer.length) {
    outLayer.forEach(function (n, i) {
      var p = probs[i], isPred = i === pred;
      n.mesh.scale.setScalar(isPred ? Math.max(1.9, 0.8 + p * 3.2) : 0.8 + p * 3.2);
      n.mesh.material.color.copy(isPred ? AMBER : CYAN.clone().lerp(DIM, 1 - Math.min(1, p * 4)));
      n.mesh.material.opacity = isPred ? 1 : 0.45 + Math.min(0.4, p * 2);
    });
    if (pred >= 0 && outLayer[pred]) {
      halo = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTexture(), transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }));
      halo.position.copy(outLayer[pred].pos); halo.scale.setScalar(2.6);
      group.add(halo);
    }
  }

  // ----- idle/predict page: input neurons react to filled fields -----
  var filled = [];
  window.addEventListener("fields", function (e) {
    filled = e.detail || [];
    nodes[0].forEach(function (n, i) {
      var on = !!filled[i];
      n.mesh.material.color.copy(on ? AMBER : CYAN);
      n.mesh.scale.setScalar(on ? 1.7 : 1);
    });
  });

  // ----- travelling signals -----
  function dotTexture() {
    var c = document.createElement("canvas"); c.width = c.height = 64;
    var g = c.getContext("2d"), r = g.createRadialGradient(32, 32, 0, 32, 32, 32);
    r.addColorStop(0, "rgba(255,255,255,1)"); r.addColorStop(0.5, "rgba(255,255,255,0.6)"); r.addColorStop(1, "rgba(255,255,255,0)");
    g.fillStyle = r; g.fillRect(0, 0, 64, 64);
    return new THREE.CanvasTexture(c);
  }
  var PULSES = reduce ? 0 : 46, pulses = [];
  var pGeo = new THREE.BufferGeometry();
  var pPos = new Float32Array(PULSES * 3);
  pGeo.setAttribute("position", new THREE.BufferAttribute(pPos, 3));
  var pPoints = new THREE.Points(pGeo, new THREE.PointsMaterial({
    color: 0xbfefff, size: 0.28, map: dotTexture(), transparent: true, opacity: 1, depthWrite: false, blending: THREE.AdditiveBlending }));
  group.add(pPoints);

  function newPulse(p) {
    p = p || {};
    p.layer = Math.floor(Math.random() * (nodes.length - 1));
    p.t = Math.random();
    p.speed = 0.25 + Math.random() * 0.35;
    p.a = nodes[p.layer][Math.floor(Math.random() * nodes[p.layer].length)];
    p.b = pickTarget(p.layer + 1);
    return p;
  }
  function pickTarget(layerIdx) {
    var last = layerIdx === nodes.length - 1;
    if (last && mode === "result" && pred >= 0 && Math.random() < 0.8) return nodes[layerIdx][pred];
    return nodes[layerIdx][Math.floor(Math.random() * nodes[layerIdx].length)];
  }
  for (var k = 0; k < PULSES; k++) pulses.push(newPulse());

  // ----- sizing and pointer parallax -----
  var mx = 0, my = 0;
  window.addEventListener("pointermove", function (e) {
    mx = (e.clientX / window.innerWidth - 0.5) * 2; my = (e.clientY / window.innerHeight - 0.5) * 2;
  });
  function resize() {
    var w = window.innerWidth, h = window.innerHeight, wide = w / h > 1.15 && w > 820;
    renderer.setSize(w, h, false);
    camera.aspect = w / h; camera.updateProjectionMatrix();
    if (wide) { group.scale.setScalar(0.88); group.position.set(4.7, 0, 0); }
    else { group.scale.setScalar(Math.min(0.62, (w / h) * 0.9)); group.position.set(0, 1.6, -2); }
  }
  window.addEventListener("resize", resize); resize();

  var clock = new THREE.Clock();
  function frame() {
    var t = clock.getElapsedTime();
    if (!reduce) {
      group.rotation.y = Math.sin(t * 0.18) * 0.26 + mx * 0.18;
      group.rotation.x = Math.sin(t * 0.13) * 0.1 + my * 0.12;
      for (var i = 0; i < pulses.length; i++) {
        var p = pulses[i]; p.t += p.speed * 0.016;
        if (p.t >= 1) {
          var nl = p.layer + 1;
          if (nl >= nodes.length - 1) { newPulse(p); }
          else { p.layer = nl; p.a = p.b; p.b = pickTarget(nl + 1); p.t = 0; }
        }
        var A = p.a.pos, B = p.b.pos;
        pPos[i * 3] = A.x + (B.x - A.x) * p.t; pPos[i * 3 + 1] = A.y + (B.y - A.y) * p.t; pPos[i * 3 + 2] = A.z + (B.z - A.z) * p.t;
      }
      pGeo.attributes.position.needsUpdate = true;
      if (halo) halo.scale.setScalar(2.6 + Math.sin(t * 2.4) * 0.35);
    } else {
      group.rotation.y = 0.28; group.rotation.x = 0.06;
    }
    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  }
  frame();
})();
