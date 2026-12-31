# GrainGrade

Photograph grains next to a coin and get **Accept / Check / Reject**, in English or Hindi.

## Run
    pip install -r requirements.txt
    uvicorn server:app --port 8000
Open http://localhost:8000. To use it from a phone on the same Wi-Fi, add `--host 0.0.0.0`
and open `http://<computer's IP>:8000`. There is **no login**: only do this on a network you trust,
and do not put it on the public internet. No internet connection is needed once installed.

## Get reliable results
1. Under **My varieties**, photograph a pure, whole sample of each variety you grade.
2. Select that saved variety when grading. Without it the result is never "Accept",
   because broken grains can only be compared with others in the same photo.
3. Set the pass/fail percentages in `limits.json` to your own standard. The defaults are placeholders.

## Limits
- Tested with computer-drawn grains only. Compare against hand-sorted real samples before relying on it.
- Colour checks compare grains within one photo, so a lot that is discoloured all over is not detected.
- The largest circle in the photo is taken to be the coin.

## Test
    pip install pytest httpx && python -m pytest

Fonts: Mukta (SIL Open Font License, `static/fonts/OFL.txt`).
