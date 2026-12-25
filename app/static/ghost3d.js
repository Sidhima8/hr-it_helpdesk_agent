/**
 * Interactive 3D Depth-Parallax Iridescent Ghost (zero external dependencies).
 * Uses the EXACT original ghost.png artwork + smooth ghost_depth.png height map
 * so the shape, size, glossy eyes, folds, and colors stay 100% faithful to the
 * original render while reacting in genuine smooth 3D to mouse movement.
 */
(function () {
  const VERT_SRC = `
    attribute vec2 aPos;
    varying vec2 vUv;
    void main() {
      vUv = aPos * 0.5 + 0.5;
      gl_Position = vec4(aPos, 0.0, 1.0);
    }
  `;

  const FRAG_SRC = `
    precision highp float;
    varying vec2 vUv;

    uniform sampler2D uColor;
    uniform sampler2D uDepth;
    uniform vec2 uLook;     // x: -1..1 (left/right), y: -1..1 (up/down)
    uniform float uTime;
    uniform float uAspect;  // image width / height (e.g. 426 / 559)
    uniform float uHover;   // 0..1 proximity boost
    uniform float uDark;    // 0 light, 1 dark

    void main() {
      // Fit ghost artwork cleanly inside the circular orb preserving exact aspect ratio
      vec2 p = vUv * 2.0 - 1.0;
      float scale = 1.24;
      vec2 g = p * scale;
      g.x /= uAspect;

      // Gentle living float
      g.y -= sin(uTime * 1.9) * 0.032;

      // Subtle organic bottom-skirt sway (keeps head rock-solid)
      vec2 baseUv = vec2(g.x * 0.5 + 0.5, 0.5 - g.y * 0.5);
      float skirtMask = smoothstep(0.55, 0.96, baseUv.y);
      baseUv.x += sin(uTime * 2.0 + baseUv.y * 6.0) * 0.008 * skirtMask;

      // Subtle 3D perspective tilt around the center toward cursor
      vec2 centered = baseUv - 0.5;
      float perspX = 1.0 + uLook.x * centered.x * 0.14;
      float perspY = 1.0 - uLook.y * centered.y * 0.10;
      vec2 tilted = centered / vec2(max(0.75, perspX), max(0.75, perspY)) + 0.5;

      // Slight head-follow offset
      tilted -= vec2(uLook.x * 0.025, uLook.y * 0.018);

      // Iterative 3D parallax ray-step across the depth map (creates real 3D curvature!)
      vec2 parallaxUv = tilted;
      vec2 shift = vec2(-uLook.x * 0.055, -uLook.y * 0.042);
      float d = 0.0;
      for (int i = 0; i < 4; i++) {
        if (parallaxUv.x >= 0.0 && parallaxUv.x <= 1.0 && parallaxUv.y >= 0.0 && parallaxUv.y <= 1.0) {
          d = texture2D(uDepth, parallaxUv).r;
        }
        parallaxUv = tilted + shift * (d - 0.36);
      }

      if (parallaxUv.x < 0.0 || parallaxUv.x > 1.0 || parallaxUv.y < 0.0 || parallaxUv.y > 1.0) {
        gl_FragColor = vec4(0.0);
        return;
      }

      vec4 tex = texture2D(uColor, parallaxUv);
      if (tex.a < 0.02) {
        gl_FragColor = vec4(0.0);
        return;
      }

      // Compute smooth 3D surface normal from depth map for live specular lighting
      float eps = 0.014;
      float dL = texture2D(uDepth, clamp(parallaxUv - vec2(eps, 0.0), 0.0, 1.0)).r;
      float dR = texture2D(uDepth, clamp(parallaxUv + vec2(eps, 0.0), 0.0, 1.0)).r;
      float dU = texture2D(uDepth, clamp(parallaxUv - vec2(0.0, eps), 0.0, 1.0)).r;
      float dD = texture2D(uDepth, clamp(parallaxUv + vec2(0.0, eps), 0.0, 1.0)).r;
      vec3 normal = normalize(vec3((dL - dR) * 3.2, (dU - dD) * 3.2, 1.0));

      // Live glossy specular sheen that glides naturally as you move the cursor
      vec3 lightDir = normalize(vec3(uLook.x * 0.9 + 0.15, -uLook.y * 0.75 + 0.55, 0.85));
      vec3 viewDir = vec3(0.0, 0.0, 1.0);
      vec3 halfVec = normalize(lightDir + viewDir);
      float spec = pow(max(dot(normal, halfVec), 0.0), 26.0);

      // Soft iridescent rim enhancement on edges when interacting
      float fres = pow(clamp(1.0 - normal.z, 0.0, 1.0), 2.2);
      vec3 rimCol = mix(vec3(0.32, 0.84, 1.0), vec3(0.84, 0.48, 1.0), clamp(parallaxUv.x, 0.0, 1.0));

      // Avoid blowing out the glossy dark eyes
      float lum = dot(tex.rgb, vec3(0.299, 0.587, 0.114));
      float bodyMask = smoothstep(0.08, 0.35, lum);

      vec3 col = tex.rgb;
      col += vec3(1.0) * spec * (0.16 + 0.12 * uHover) * (0.35 + 0.65 * bodyMask);
      col += rimCol * fres * (0.10 + 0.12 * uHover) * bodyMask;
      // Subtle lift in dark mode so the peach/cyan glow pops beautifully
      col = mix(col, col * 1.04, uDark);

      gl_FragColor = vec4(clamp(col, 0.0, 1.0), tex.a);
    }
  `;

  function compileShader(gl, type, src) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, src);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      console.warn("Ghost3D shader error:", gl.getShaderInfoLog(shader));
      gl.deleteShader(shader);
      return null;
    }
    return shader;
  }

  function loadTexture(gl, url) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => {
        const tex = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
        resolve({ tex, width: img.naturalWidth || 426, height: img.naturalHeight || 559 });
      };
      img.onerror = reject;
      img.src = url;
    });
  }

  window.initGhost3D = function initGhost3D(canvas, fallbackImg) {
    if (!canvas) return null;
    const gl = canvas.getContext("webgl", { alpha: true, antialias: true, premultipliedAlpha: false });
    if (!gl) {
      if (fallbackImg) fallbackImg.style.display = "block";
      canvas.style.display = "none";
      return null;
    }

    const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
    if (!vs || !fs) {
      if (fallbackImg) fallbackImg.style.display = "block";
      canvas.style.display = "none";
      return null;
    }

    const program = gl.createProgram();
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      if (fallbackImg) fallbackImg.style.display = "block";
      canvas.style.display = "none";
      return null;
    }

    gl.useProgram(program);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const aPos = gl.getAttribLocation(program, "aPos");
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

    const uColor = gl.getUniformLocation(program, "uColor");
    const uDepth = gl.getUniformLocation(program, "uDepth");
    const uLook = gl.getUniformLocation(program, "uLook");
    const uTime = gl.getUniformLocation(program, "uTime");
    const uAspect = gl.getUniformLocation(program, "uAspect");
    const uHover = gl.getUniformLocation(program, "uHover");
    const uDark = gl.getUniformLocation(program, "uDark");

    // Show fallback smoothly until textures finish loading
    if (fallbackImg) fallbackImg.style.display = "block";
    canvas.style.display = "none";

    let tracking = true;
    let targetX = 0, targetY = 0;
    let lookX = 0, lookY = 0;
    let hover = 0, hoverTarget = 0;
    let ready = false;
    let aspect = 426 / 559;
    let colorTex = null, depthTex = null;
    const start = performance.now();

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    function resize() {
      const w = Math.max(120, Math.round(canvas.clientWidth * dpr));
      const h = Math.max(120, Math.round(canvas.clientHeight * dpr));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
        gl.viewport(0, 0, w, h);
      }
    }
    window.addEventListener("resize", resize);

    function onMove(e) {
      if (!tracking) return;
      const rect = canvas.getBoundingClientRect();
      if (!rect.width) return;
      const gx = rect.left + rect.width * 0.5;
      const gy = rect.top + rect.height * 0.5;
      const maxD = Math.max(window.innerWidth, window.innerHeight) * 0.38;
      targetX = Math.max(-1, Math.min(1, (e.clientX - gx) / maxD));
      targetY = Math.max(-1, Math.min(1, (e.clientY - gy) / maxD));
      const dist = Math.hypot(e.clientX - gx, e.clientY - gy);
      hoverTarget = dist < rect.width * 1.15 ? 1.0 : 0.0;
    }
    window.addEventListener("mousemove", onMove);
    document.addEventListener("mouseleave", () => {
      if (tracking) { targetX = 0; targetY = 0; hoverTarget = 0; }
    });

    Promise.all([
      loadTexture(gl, "/static/ghost.png?v=5"),
      loadTexture(gl, "/static/ghost_depth.png?v=1"),
    ])
      .then(([cTex, dTex]) => {
        colorTex = cTex.tex;
        depthTex = dTex.tex;
        aspect = cTex.width / cTex.height;
        ready = true;
        if (fallbackImg) fallbackImg.style.display = "none";
        canvas.style.display = "block";
        resize();
      })
      .catch((err) => {
        console.warn("Ghost3D texture load failed, using PNG fallback:", err);
      });

    function frame(now) {
      if (ready) {
        resize();
        const t = (now - start) * 0.001;
        const lerp = tracking ? 0.11 : 0.08;
        lookX += (targetX - lookX) * lerp;
        lookY += (targetY - lookY) * lerp;
        hover += (hoverTarget - hover) * 0.09;

        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.useProgram(program);

        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, colorTex);
        gl.uniform1i(uColor, 0);

        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, depthTex);
        gl.uniform1i(uDepth, 1);

        gl.uniform2f(uLook, lookX, lookY);
        gl.uniform1f(uTime, t);
        gl.uniform1f(uAspect, aspect);
        gl.uniform1f(uHover, hover);
        gl.uniform1f(uDark, document.documentElement.getAttribute("data-theme") === "dark" ? 1.0 : 0.0);

        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }
      requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);

    return {
      setTracking(enabled) {
        tracking = Boolean(enabled);
        if (!tracking) {
          targetX = 0;
          targetY = 0;
          hoverTarget = 0;
        }
      },
      resetLook() {
        targetX = 0;
        targetY = 0;
        hoverTarget = 0;
      },
    };
  };
})();
