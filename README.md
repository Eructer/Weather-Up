# Weather-Up

Machine Learning Model trained on weather data to predict how you should dress for the weather

## Setup

Create virtual environment and install dependencies

```bash
> python3 -m venv .venv
>
> source .venv/bin/activate
>
> pip install -r requirements.txt
```

Then you're ready to run the notebook

**The model should be trainable using just your CPU, no GPU is required**

## Demo

The demo is built on `fastapi`

To run the demo (starting at the root folder)

```bash
> cd demo
>
> fastapi dev
```

Then visit [localhost:8000](http://localhost:8000)

The model and pipeline should already be trained and saved in the demo folder, so you shouldn't have to train the model and save it.