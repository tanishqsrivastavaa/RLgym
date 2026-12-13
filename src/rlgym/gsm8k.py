import datasets
import re

new_dataset = datasets.load_dataset("openai/gsm8k", "main")
# print(new_dataset["test"][0])


def extract_reference(answer):
    final = answer.split("####")[-1]
    return final.strip().replace(",", "")


# print(repr(extract_reference(new_dataset["test"][0]["answer"])))


def extract_prediction(completion):
    if "####" in completion:
        part = completion.split("####")[-1]
    else:
        part = completion

    numbers = re.findall(r"-?\d[\d,]*\.?\d*", part)

    # Steps 4–5: return None, or the last number without commas
    if not numbers:
        return None
    return numbers[-1].replace(",", "")


# print(extract_prediction("So the total is 5 + 15. #### 1,200"))  # 1200
# print(extract_prediction("The shirt costs $20."))  # 20.  <- see below
# print(extract_prediction("#### -3"))  # -3
# print(extract_prediction("I am not sure."))  # None
