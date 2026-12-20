import taichi as ti
import taichi.math as tm

ti.init(arch=ti.gpu)

n = 320
pixels = ti.field(dtype=float, shape=(n * 2, n * 2))

@ti.func
def complex_sqr(z: tm.vec2) -> tm.vec2:
    return tm.vec2(z.x * z.x - z.y * z.y, 2.0 * z.x * z.y)

@ti.func
def complex_div(a: tm.vec2, b: tm.vec2) -> tm.vec2:
    denom = b.x * b.x + b.y * b.y
    return tm.vec2(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y) / denom

@ti.kernel # Don't understand the math, but I do understand the code!
def paint(t: float):
    for i, j in pixels:
        c = tm.vec2((i / n - 1.25) * 2.0, (0.75 - j / n) * 2.0)
        z = tm.vec2(0.0, 0.0)
        iterations = 0
        max_iter = 64
        while tm.length(z) <= 2.0 and iterations < max_iter:
            z = complex_sqr(ti.abs(z)) + c
            iterations += 1
            
        pixels[i, j] = iterations / max_iter if iterations < max_iter else 0.0

gui = ti.GUI("Taichi Display Test", res=(n * 2, n * 2))

i = 0
while gui.running:
    paint(i * 0.03)
    gui.set_image(pixels)
    gui.show()
    i += 1