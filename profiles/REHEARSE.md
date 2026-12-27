# Switch regions without losing a draft

This keyboard check uses the [generated rosettes](../roi/EXAMPLE.md).
The scores are invented. No scan, model or weights are involved.
From the project root, use the demo environment and a new directory.
Skip the first command if you already generated this set.

```sh
python -I -B roi/example.py rosettes
python -B profiles/depth_desk.py --regions rosettes
```

Open the printed loopback address in one tab. Keep it private. A switch briefly
carries the parent coordinates and Z in the address fragment, which the page
clears. Your browser may retain addresses.

## Follow the focus ring

Use **Tab** to move forward and **Shift+Tab** to move back. Press **Ctrl+A**
before typing a new number. Wait for each region to finish loading.

1. Check **Generated demo** and **Active region-0001**. Tab to the **Render Z**
   number beside the slider. Enter **3** and press **Enter**. The map reads
   **204** and the stored depth byte reads **51**.
2. Shift+Tab back to the **Region** list. Press **Down** to choose
   `region-0002`. The active region stays `0001`. Tab to the **Y** beside
   **Parent X** and type **246**. Shift+Tab twice to **Open** and press
   **Enter**. Focus should return to Y with 246 intact. **Copy local XY** is
   disabled. Press **Esc** to restore 240.
3. Shift+Tab to **Parent X** and type **517**. Tab through Y, Go and 0001 to
   **0002** under **Matches**. Press **Enter**. Focus should return to X with
   517 intact. Press **Esc** to restore 432.
4. Tab to **0002** again and press **Enter**. Check **Address**. Parent
   (432, 240), Z 3 and both bytes stay fixed. Local (160, 160) becomes
   (32, 128). Tab to **0001** and press **Enter** to reverse the switch.

At 390 px wide, scroll down to read the profile. Focus should stay visible
without scrolling sideways. Close the tab and press **Ctrl+C** in the terminal
to stop the server.

We checked these keyboard handoffs in headless Edge on Windows at 390 and
860 px. Phone touch input and screen-reader speech remain untested. Real
[region sets](DESK.md#open-a-region-set) can disagree at the same parent pixel.
