import { useEffect, useRef } from "react";

export default function NetworkBackground() {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;

    let width = 0;
    let height = 0;
    let dpr = 1;
    let animationId;
    let lastTime = 0;

    const reduceMotion = window.matchMedia(
      "(prefers-reduced-motion: reduce)"
    ).matches;

    const mouse = {
      x: -1000,
      y: -1000,
      active: false,
    };

    let nodes = [];

    const createNodes = () => {
      const count = Math.min(
        95,
        Math.max(40, Math.floor((width * height) / 16500))
      );

      nodes = Array.from({ length: count }, (_, i) => ({
        x: Math.random() * width,
        y: Math.random() * height,
        vx: (Math.random() - 0.5) * 0.34,
        vy: (Math.random() - 0.5) * 0.34,
        radius: Math.random() * 1.6 + 1.1,
        phase: Math.random() * Math.PI * 2,
        color: i % 2 === 0 ? "34, 211, 238" : "168, 85, 247",
      }));
    };

    const resize = () => {
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = window.innerWidth;
      height = window.innerHeight;

      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      createNodes();
      draw(0);
    };

    const onPointerMove = (event) => {
      mouse.x = event.clientX;
      mouse.y = event.clientY;
      mouse.active = true;
    };

    const onPointerLeave = () => {
      mouse.active = false;
    };

    const draw = (time = 0) => {
      ctx.clearRect(0, 0, width, height);

      // Lueur cyan/violet qui suit le curseur
      if (mouse.active) {
        const glow = ctx.createRadialGradient(
          mouse.x, mouse.y, 0,
          mouse.x, mouse.y, 400
        );

        glow.addColorStop(0, "rgba(168, 85, 247, 0.16)");
        glow.addColorStop(0.45, "rgba(34, 211, 238, 0.09)");
        glow.addColorStop(1, "rgba(3, 9, 30, 0)");

        ctx.fillStyle = glow;
        ctx.fillRect(0, 0, width, height);
      }

      // Lueur ambiante bleu nuit / cyan / violet
      const ambient = ctx.createRadialGradient(
        width * 0.25, height * 0.3, 0,
        width * 0.5, height * 0.5, Math.max(width, height) * 0.75
      );

      ambient.addColorStop(0, "rgba(34, 211, 238, 0.06)");
      ambient.addColorStop(0.5, "rgba(124, 58, 237, 0.05)");
      ambient.addColorStop(1, "rgba(3, 9, 30, 0)");

      ctx.fillStyle = ambient;
      ctx.fillRect(0, 0, width, height);

      nodes.forEach((node) => {
        if (!reduceMotion) {
          node.x += node.vx;
          node.y += node.vy;

          if (node.x < -10 || node.x > width + 10) node.vx *= -1;
          if (node.y < -10 || node.y > height + 10) node.vy *= -1;

          if (mouse.active) {
            const dx = node.x - mouse.x;
            const dy = node.y - mouse.y;
            const distance = Math.hypot(dx, dy);

            if (distance < 150 && distance > 0) {
              const force = (150 - distance) / 150;
              node.x += (dx / distance) * force * 0.65;
              node.y += (dy / distance) * force * 0.65;
            }
          }
        }
      });

      for (let i = 0; i < nodes.length; i++) {
        const a = nodes[i];

        for (let j = i + 1; j < nodes.length; j++) {
          const b = nodes[j];
          const dx = a.x - b.x;
          const dy = a.y - b.y;
          const distance = Math.hypot(dx, dy);

          if (distance < 160) {
            const opacity = (1 - distance / 160) * 0.26;
            const grad = ctx.createLinearGradient(a.x, a.y, b.x, b.y);
            grad.addColorStop(0, `rgba(34, 211, 238, ${opacity})`);
            grad.addColorStop(1, `rgba(168, 85, 247, ${opacity})`);

            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.strokeStyle = grad;
            ctx.lineWidth = 0.85;
            ctx.stroke();
          }
        }

        if (mouse.active) {
          const distance = Math.hypot(a.x - mouse.x, a.y - mouse.y);

          if (distance < 195) {
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(mouse.x, mouse.y);
            ctx.strokeStyle = `rgba(34, 211, 238, ${(1 - distance / 195) * 0.28})`;
            ctx.lineWidth = 0.95;
            ctx.stroke();
          }
        }

        const pulse = reduceMotion
          ? 1
          : 0.78 + Math.sin(time * 0.0016 + a.phase) * 0.24;

        ctx.beginPath();
        ctx.arc(a.x, a.y, a.radius * pulse, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(${a.color}, 0.9)`;
        ctx.shadowBlur = 14;
        ctx.shadowColor = `rgba(${a.color}, 0.75)`;
        ctx.fill();
        ctx.shadowBlur = 0;
      }
    };

    const animate = (time) => {
      if (time - lastTime > 16) {
        draw(time);
        lastTime = time;
      }

      if (!reduceMotion) {
        animationId = requestAnimationFrame(animate);
      }
    };

    window.addEventListener("resize", resize);
    window.addEventListener("pointermove", onPointerMove, { passive: true });
    window.addEventListener("pointerleave", onPointerLeave);

    resize();

    if (!reduceMotion) {
      animationId = requestAnimationFrame(animate);
    }

    return () => {
      cancelAnimationFrame(animationId);
      window.removeEventListener("resize", resize);
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerleave", onPointerLeave);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      className="network-bg"
      aria-hidden="true"
    />
  );
}
