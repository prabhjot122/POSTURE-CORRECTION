from pi5neo import Pi5Neo
import time

neo = Pi5Neo('/dev/spidev0.0', 8, 800)

def loading_bar(neo):
    neo.fill_strip(25, 6, 0)
    neo.update_strip()
    time.sleep(5)
    neo.clear_strip()
    neo.update_strip()

loading_bar(neo)
