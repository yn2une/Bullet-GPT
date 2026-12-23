import torch

from bullet_gpt.checkpoint import load_checkpoint


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, tokenizer = load_checkpoint("checkpoints/latest.pt", device)

    while True:
        prompt = input("Prompt: ")

        if prompt == "exit":
            break

        if not prompt:
            continue

        try:
            input_ids = torch.tensor(
                [tokenizer.encode(prompt)], dtype=torch.long, device=device
            )
        except KeyError as e:
            print(f"Unknown character: {e}")
            continue
        output_ids = model.generate(input_ids, max_new_tokens=200)
        output = tokenizer.decode(output_ids[0].tolist())
        print(output)


if __name__ == "__main__":
    main()
