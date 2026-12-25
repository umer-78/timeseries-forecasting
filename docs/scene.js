// The hero's scene: monthly sales wound round a post, one turn a year, so each December stands above the last one. A forecast
// runs six months ahead in orange. As time moves on, the real months arrive in blue and the forecast starts again.
export default function wind(s) {
  const { THREE, live, night, root, tick, label, plain, tilt, INK, lite } = s;
  const D = live.sales;
  if (!D) return;
  const { y, folds, first, ahead } = D;
  const n = y.length;
  const group = new THREE.Group();
  const step = 0.056;
  const R = 0.62;
  const M = new THREE.Matrix4();
  const Q = new THREE.Quaternion();
  const P = new THREE.Vector3();
  const V = new THREE.Vector3();
  const UP = new THREE.Vector3(0, 1, 0);
  const K = new THREE.Color();
  const lo = Math.min(...y) * 0.72;
  const hi = Math.max(...y);
  const len = (v) => 0.12 + ((v - lo) / (hi - lo)) * 1.75;
  const real = new THREE.Color(night ? '#5b9bff' : '#2f6fd0');
  const pale = new THREE.Color(night ? '#2c4d86' : '#a9c3ea');
  const guess = new THREE.Color(night ? '#ffa24d' : '#ee7a1c');
  root.add(group);
  tilt(0.3);
  group.position.y = (-n * step) / 2;
  const bars = plain(
    new THREE.InstancedMesh(
      new THREE.BoxGeometry(1, 0.17, 0.3),
      new THREE.MeshStandardMaterial({ roughness: 0.5, metalness: 0 }),
      n,
    ),
  );
  bars.frustumCulled = false;
  bars.userData.loose = true;
  group.add(bars);
  const post = plain(
    new THREE.Mesh(
      new THREE.CylinderGeometry(R, R, n * step + 0.5, lite ? 24 : 48),
      new THREE.MeshStandardMaterial({ color: INK, transparent: true, opacity: night ? 0.1 : 0.06, roughness: 0.8 }),
    ),
  );
  post.position.y = (n * step) / 2;
  post.userData.loose = true;
  group.add(post);
  const frame = plain(new THREE.Mesh(new THREE.BoxGeometry(4.6, n * step + 0.3, 1), new THREE.MeshBasicMaterial()));
  frame.visible = false;
  frame.position.y = (n * step) / 2;
  group.add(frame); // what the camera frames
  const angle = (i) => ((i % 12) / 12) * Math.PI * 2;
  const spin = new THREE.Group();
  group.add(spin);
  spin.add(bars);
  const pin = (i, r) => {
    const o = new THREE.Object3D();
    o.position.set(Math.cos(angle(i)) * r, i * step, -Math.sin(angle(i)) * r);
    spin.add(o);
    return o;
  };
  label('December', pin(n - 1, 2.35), { dy: -12 });
  label('February', pin(n - 11, 1.75), { dy: -8, shy: true });
  label('2020', pin(0, 1.5), { dy: 12, shy: true });
  let at = first;
  let rest = 0;
  const size = new Float32Array(n);
  const tint = new Float32Array(n);
  tick.push((t, dt) => {
    if (live.restart) {
      at = first;
      rest = 0;
      live.restart = false;
    }
    if (live.hold === undefined) {
      if (at < n - ahead) at = Math.min(n - ahead, at + dt * 2.1);
      else if ((rest += dt) > 4) {
        at = first;
        rest = 0;
      }
    } else at += (live.hold - at) * Math.min(1, dt * 5);
    const now = Math.min(n - ahead, Math.floor(at + 1e-6));
    const f = folds[now];
    live.at?.(now);
    for (let i = 0; i < n; i++) {
      const known = i < now;
      const soon = !known && i < now + ahead;
      const goal = known ? len(y[i]) : soon ? len(f[i - now]) : 0;
      const k = 1 - Math.exp(-dt * (soon ? 7 : 10));
      size[i] += (goal - size[i]) * k;
      tint[i] += ((soon ? 1 : 0) - tint[i]) * k;
      const a = angle(i);
      const r = R + size[i] / 2;
      bars.setMatrixAt(
        i,
        M.compose(
          P.set(Math.cos(a) * r, i * step, -Math.sin(a) * r),
          Q.setFromAxisAngle(UP, a),
          V.set(Math.max(0.0001, size[i]), size[i] < 0.02 ? 0.0001 : 1, 1),
        ),
      );
      bars.setColorAt(
        i,
        K.copy(pale)
          .lerp(real, Math.min(1, Math.max(0, (y[i] - lo) / (hi - lo)) * 1.25))
          .lerp(guess, tint[i]),
      );
    }
    bars.instanceMatrix.needsUpdate = bars.instanceColor.needsUpdate = true;
    spin.rotation.y = -0.5 + Math.sin(t * 0.16) * 0.55;
  });
}
