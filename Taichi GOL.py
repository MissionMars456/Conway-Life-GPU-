import taichi as ti
import time
import numpy as np

ti.init(arch=ti.gpu)

n = 320
pixels = ti.field(dtype=ti.f32, shape=(round(n * 1.7778), n))
nextPixels = ti.field(dtype=ti.f32, shape=(round(n * 1.7778), n))
displayPixels = ti.field(dtype=ti.f32, shape=(round(n * 1.7778), n))



@ti.func
def find_neighbors(posx, posy):
    neighbors = 0
    for i in range(-1,2):
        for j in range(-1,2):
            if not(i == 0 and j == 0):
                row = (posx + i) % pixels.shape[0]
                col = (posy + j) % pixels.shape[1]
                neighborPixel = pixels[row,col]

                if neighborPixel == 1:
                    neighbors += 1
    
    return neighbors

def initialize():
    start_x = pixels.shape[0] // 2 - 18
    start_y = pixels.shape[1] // 2 - 4
    points = np.array(((24, 0), (22, 1), (24, 1), (12, 2), (13, 2), (20, 2), (21, 2), (34, 2), (35, 2), (11, 3), (15, 3), (20, 3), (21, 3), (34, 3), (35, 3), (0, 4), (1, 4), (10, 4), (16, 4), (20, 4), (21, 4), (0, 5), (1, 5), (10, 5), (14, 5), (16, 5), (17, 5), (22, 5), (24, 5), (10, 6), (16, 6), (24, 6), (11, 7), (15, 7), (12, 8), (13, 8)), dtype=np.int32)
    seed = np.zeros(pixels.shape, dtype=np.float32)
    seed[start_x + points[:, 0], start_y + points[:, 1]] = 1
    pixels.from_numpy(seed)

@ti.kernel
def update_pixels():
    for i, j in pixels:
        pixels[i, j] = nextPixels[i, j]

@ti.kernel
def prepare_display():
    for x, y in pixels:
        displayPixels[x, pixels.shape[1] - 1 - y] = pixels[x, y]

@ti.kernel
def process_next_frame(t: float):
    for i, j in pixels:
        neighbors = find_neighbors(i,j)

        if pixels[i,j] == 1:
            if neighbors == 2 or neighbors == 3:
                nextPixels[i, j] = 1
            else:
                nextPixels[i, j] = 0
        else:
            if neighbors == 3:
                nextPixels[i, j] = 1
            else:
                nextPixels[i, j] = 0




gui = ti.GUI("Taichi GOL", res=(round(n * 1.7778), n))

initialize()

i = 0
while gui.running:
    prepare_display()
    gui.set_image(displayPixels)
    gui.show()
    process_next_frame(i * 0.01)

    update_pixels()
    i += 1