from load import model, tokenizer
from gsm8k import extract_reference, extract_prediction, new_dataset
import time, json
import torch


def is_correct(pred, ref):
    if pred is None:
        return False
    pred = float(pred)
    ref = float(ref)
    return pred == ref


INSTRUCTION = "\nSolve step by step. End your answer with '#### <number>'."


def build_prompt(question):
    chat = [{"role": "user", "content": question + INSTRUCTION}]
    return tokenizer.apply_chat_template(
        chat, tokenize=False, add_generation_prompt=True
    )


# print(build_prompt(new_dataset["test"][0]["question"]))


if __name__ == "__main__":
    N = 200
    BATCH = 8
    test = new_dataset["test"].select(range(N))

    correct = 0
    formatted = 0
    start = time.time()

    with open("baseline.jsonl", "w") as f:
        for i in range(0, N, BATCH):
            batch = test[i : i + BATCH]
            prompts = [build_prompt(q) for q in batch["question"]]
            inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(
                model.device
            )

            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=512, do_sample=False)

            new_tokens = outputs[:, inputs["input_ids"].shape[1] :]
            completions = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

            for question, answer, completion in zip(
                batch["question"], batch["answer"], completions
            ):
                ref = extract_reference(answer)
                pred = extract_prediction(completion)
                ok = is_correct(pred, ref)
                correct += ok
                formatted += "####" in completion
                f.write(
                    json.dumps(
                        {
                            "question": question,
                            "completion": completion,
                            "pred": pred,
                            "ref": ref,
                            "correct": ok,
                        }
                    )
                    + "\n"
                )

            done = i + BATCH
            print(f"{done}/{N}  acc {correct / done:.1%}  {time.time() - start:.0f}s")

    print(f"Accuracy: {correct}/{N} = {correct / N:.1%}")
    print(f"Format:   {formatted}/{N} = {formatted / N:.1%}")
