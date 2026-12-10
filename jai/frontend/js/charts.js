/**
 * Canvas 2D charting and trajectory rendering module for VISIONTRACK AI.
 */
window.VisionCharts = (function () {
  function drawGrid(ctx, w, h, rows = 4, cols = 4) {
    ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
    ctx.lineWidth = 1;
    for (let i = 1; i < rows; i++) {
      const y = (h / rows) * i;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }
    for (let j = 1; j < cols; j++) {
      const x = (w / cols) * j;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }
  }

  function drawTimeSeriesChart(canvas, values, opts = {}) {
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    ctx.fillStyle = "#0b1120";
    ctx.fillRect(0, 0, w, h);
    drawGrid(ctx, w, h, 4, 6);

    const padL = 44;
    const padR = 14;
    const padT = 14;
    const padB = 22;

    if (!values || values.length < 2) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = "500 12px Inter, sans-serif";
      ctx.fillText("Waiting for tracked object motion frames...", padL, h * 0.52);
      return;
    }

    let minVal = opts.fixedMin !== undefined ? opts.fixedMin : Math.min(...values);
    let maxVal = opts.fixedMax !== undefined ? opts.fixedMax : Math.max(...values);
    if (minVal === maxVal) {
      minVal -= 1;
      maxVal += 1;
    }
    const range = maxVal - minVal;
    const strokeColor = opts.color || "#3B82F6";

    // Zero line if range crosses 0
    if (minVal < 0 && maxVal > 0) {
      const zy = padT + ((maxVal - 0) / range) * (h - padT - padB);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(padL, zy);
      ctx.lineTo(w - padR, zy);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Y-axis labels
    ctx.fillStyle = "#94a3b8";
    ctx.font = "500 10px Inter, sans-serif";
    ctx.fillText(maxVal.toFixed(1), 6, padT + 8);
    ctx.fillText(minVal.toFixed(1), 6, h - padB);

    const grad = ctx.createLinearGradient(0, padT, 0, h - padB);
    grad.addColorStop(0, opts.fillTop || "rgba(59, 130, 246, 0.32)");
    grad.addColorStop(1, "rgba(11, 17, 32, 0.0)");

    ctx.beginPath();
    let lastX = padL;
    let lastY = h - padB;
    values.forEach((v, i) => {
      const x = padL + (i / Math.max(1, values.length - 1)) * (w - padL - padR);
      const y = padT + ((maxVal - v) / range) * (h - padT - padB);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
      lastX = x;
      lastY = y;
    });
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 2.4;
    ctx.stroke();

    ctx.lineTo(w - padR, h - padB);
    ctx.lineTo(padL, h - padB);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    ctx.fillStyle = strokeColor;
    ctx.beginPath();
    ctx.arc(lastX, lastY, 3.6, 0, Math.PI * 2);
    ctx.fill();
  }

  function drawCategoryBarChart(canvas, countsMap) {
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    ctx.fillStyle = "#0b1120";
    ctx.fillRect(0, 0, w, h);
    drawGrid(ctx, w, h, 4, 1);

    const entries = Object.entries(countsMap || {});
    if (!entries.length) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = "500 12px Inter, sans-serif";
      ctx.fillText("No category data yet.", 20, h * 0.5);
      return;
    }

    const palette = {
      car: "#3B82F6",
      person: "#22C55E",
      truck: "#F59E0B",
      bus: "#06B6D4",
      motorcycle: "#A855F7",
      drone: "#EC4899",
    };

    const maxCount = Math.max(1, ...entries.map(([, v]) => v));
    const padX = 34;
    const padB = 34;
    const padT = 24;
    const slotW = (w - padX * 2) / entries.length;
    const barW = Math.min(48, slotW * 0.55);

    entries.forEach(([cls, count], idx) => {
      const cx = padX + slotW * idx + slotW * 0.5;
      const barH = (count / maxCount) * (h - padT - padB);
      const x = cx - barW * 0.5;
      const y = h - padB - barH;
      const color = palette[cls.toLowerCase()] || "#06B6D4";

      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.roundRect ? ctx.roundRect(x, y, barW, barH, [6, 6, 0, 0]) : ctx.rect(x, y, barW, barH);
      ctx.fill();

      ctx.fillStyle = "#F8FAFC";
      ctx.font = "600 11px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(String(count), cx, y - 6);

      ctx.fillStyle = "#94A3B8";
      ctx.font = "500 11px Inter, sans-serif";
      ctx.fillText(cls.charAt(0).toUpperCase() + cls.slice(1), cx, h - 12);
    });
    ctx.textAlign = "left";
  }

  function drawTrajectory2D(canvas, points, opts = {}) {
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    ctx.fillStyle = "#0b1120";
    ctx.fillRect(0, 0, w, h);
    drawGrid(ctx, w, h, 6, 8);

    const frameW = Math.max(1, opts.frameWidth || 640);
    const frameH = Math.max(1, opts.frameHeight || 360);
    const pad = 28;
    const toX = (px) => pad + (px / frameW) * (w - pad * 2);
    const toY = (py) => pad + (py / frameH) * (h - pad * 2);

    if (!points || points.length === 0) {
      ctx.fillStyle = "#94A3B8";
      ctx.font = "500 13px Inter, sans-serif";
      ctx.fillText("Select an object in Object Tracking to view its 2D trajectory.", pad, h * 0.5);
      return;
    }

    const sliceCount = opts.limitCount !== undefined ? Math.max(1, opts.limitCount) : points.length;
    const subset = points.slice(0, sliceCount);

    // Optional density heatmap
    if (opts.showHeatmap) {
      subset.forEach((pt) => {
        const x = toX(pt.cx);
        const y = toY(pt.cy);
        const g = ctx.createRadialGradient(x, y, 2, x, y, 28);
        g.addColorStop(0, "rgba(245, 158, 11, 0.24)");
        g.addColorStop(0.5, "rgba(239, 68, 68, 0.09)");
        g.addColorStop(1, "rgba(11, 17, 32, 0)");
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(x, y, 28, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    // Distinct Orange trajectory path (#F59E0B)
    if (subset.length >= 2) {
      ctx.strokeStyle = "#F59E0B";
      ctx.lineWidth = 3;
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.beginPath();
      subset.forEach((pt, idx) => {
        const x = toX(pt.cx);
        const y = toY(pt.cy);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();

      // Direction arrows along path
      if (opts.showArrows !== false) {
        const step = Math.max(4, Math.floor(subset.length / 10));
        for (let i = step; i < subset.length; i += step) {
          const p0 = subset[i - 1];
          const p1 = subset[i];
          const x0 = toX(p0.cx);
          const y0 = toY(p0.cy);
          const x1 = toX(p1.cx);
          const y1 = toY(p1.cy);
          const ang = Math.atan2(y1 - y0, x1 - x0);
          const dist = Math.hypot(x1 - x0, y1 - y0);
          if (dist < 1.5) continue;

          ctx.fillStyle = "#06B6D4";
          ctx.beginPath();
          ctx.moveTo(x1 + Math.cos(ang) * 7, y1 + Math.sin(ang) * 7);
          ctx.lineTo(x1 + Math.cos(ang + 2.5) * 6, y1 + Math.sin(ang + 2.5) * 6);
          ctx.lineTo(x1 + Math.cos(ang - 2.5) * 6, y1 + Math.sin(ang - 2.5) * 6);
          ctx.closePath();
          ctx.fill();
        }
      }
    }

    // Start marker (Green)
    const startPt = subset[0];
    const sx = toX(startPt.cx);
    const sy = toY(startPt.cy);
    ctx.fillStyle = "#22C55E";
    ctx.beginPath();
    ctx.arc(sx, sy, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.font = "600 11px Inter, sans-serif";
    ctx.fillText("START", sx + 9, sy + 4);

    // End / current marker (Orange)
    const endPt = subset[subset.length - 1];
    const ex = toX(endPt.cx);
    const ey = toY(endPt.cy);
    ctx.strokeStyle = "rgba(245, 158, 11, 0.4)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(ex, ey, 11, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = "#F59E0B";
    ctx.beginPath();
    ctx.arc(ex, ey, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillText("CURRENT", ex + 10, ey + 4);
  }

  function drawEvaluationComparisonChart(canvas, benchmark, current) {
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    ctx.fillStyle = "#0b1120";
    ctx.fillRect(0, 0, w, h);
    drawGrid(ctx, w, h, 4, 1);

    const labels = ["MOTA", "IDF1", "Precision", "Recall"];
    const benchVals = [benchmark.mota, benchmark.idf1, benchmark.precision, benchmark.recall];
    const curVals = [current.mota, current.idf1, current.precision, current.recall];

    const padX = 40;
    const padB = 34;
    const padT = 28;
    const groupW = (w - padX * 2) / labels.length;
    const barW = 22;

    // Legend
    ctx.font = "600 11px Inter, sans-serif";
    ctx.fillStyle = "#3B82F6";
    ctx.fillRect(padX, 8, 10, 10);
    ctx.fillStyle = "#94A3B8";
    ctx.fillText("Benchmark Ref", padX + 15, 17);

    ctx.fillStyle = "#22C55E";
    ctx.fillRect(padX + 125, 8, 10, 10);
    ctx.fillStyle = "#94A3B8";
    ctx.fillText("Active Session", padX + 140, 17);

    labels.forEach((lbl, idx) => {
      const gx = padX + groupW * idx + groupW * 0.5;
      const bH = (benchVals[idx] / 100) * (h - padT - padB);
      const cH = (curVals[idx] / 100) * (h - padT - padB);

      ctx.fillStyle = "#3B82F6";
      ctx.fillRect(gx - barW - 3, h - padB - bH, barW, bH);

      ctx.fillStyle = "#22C55E";
      ctx.fillRect(gx + 3, h - padB - cH, barW, cH);

      ctx.fillStyle = "#F8FAFC";
      ctx.font = "600 10px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(`${benchVals[idx].toFixed(0)}%`, gx - barW * 0.5 - 3, h - padB - bH - 5);
      ctx.fillText(`${curVals[idx].toFixed(0)}%`, gx + barW * 0.5 + 3, h - padB - cH - 5);

      ctx.fillStyle = "#94A3B8";
      ctx.font = "500 11px Inter, sans-serif";
      ctx.fillText(lbl, gx, h - 12);
    });
    ctx.textAlign = "left";
  }

  return {
    drawTimeSeriesChart,
    drawCategoryBarChart,
    drawTrajectory2D,
    drawEvaluationComparisonChart,
  };
})();
