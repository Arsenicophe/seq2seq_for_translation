import os
import sys
import yaml
import pickle
import glob
import torch
from torch.utils.data import DataLoader

# S'assurer que le dossier src est dans le path (peu importe d'où on lance le script)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))

from encoder import Encoder
from decoder import Decoder
from seq2seq import Seq2Seq
from data import TranslationDataset, collate_fn
from loss import Seq2SeqLoss
from train import train_epoch

def get_latest_checkpoint(checkpoint_dir):
    """Trouve le checkpoint le plus récent dans le dossier."""
    checkpoints = glob.glob(os.path.join(checkpoint_dir, "checkpoint_epoch_*.pt"))
    if not checkpoints:
        return None
    # Trie par date de modification pour choper le plus récent
    return max(checkpoints, key=os.path.getctime)

def main():
    # 1. Chargement de la configuration
    config_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "configs", "base.yaml"))
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Démarrage de l'entraînement sur {device}")

    # 2. Chargement des données en cache
    cache_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "data", "donnees_traitees.pkl"))
    if not os.path.exists(cache_path):
        print("❌ Erreur : Cache non trouvé.")
        print("💡 Veuillez lancer le Notebook '01_preparation_donnees.ipynb' d'abord pour générer le fichier 'data/donnees_traitees.pkl'.")
        sys.exit(1)

    print("📦 Chargement des données depuis le cache...")
    with open(cache_path, "rb") as f:
        cache = pickle.load(f)
        src_tokens, trg_tokens = cache["src_tokens"], cache["trg_tokens"]
        src_vocab, trg_vocab = cache["src_vocab"], cache["trg_vocab"]

    # 3. Préparation du DataLoader
    max_len = cfg["data"]["max_len"]
    src_filt, trg_filt = zip(*[
        (s, t) for s, t in zip(src_tokens, trg_tokens)
        if len(s) <= max_len and len(t) <= max_len
    ])
    
    print(f"📊 Paires après filtrage max_len={max_len} : {len(src_filt):,} / {len(src_tokens):,}")

    dataset = TranslationDataset(list(src_filt), list(trg_filt), src_vocab, trg_vocab)
    train_loader = DataLoader(
        dataset, 
        batch_size=cfg["data"]["batch_size"], 
        shuffle=True, 
        collate_fn=collate_fn
    )

    # 4. Initialisation du modèle et des outils
    encoder = Encoder(vocab_size=len(src_vocab), **cfg["encoder"])
    decoder = Decoder(vocab_size=len(trg_vocab), **cfg["decoder"])
    model = Seq2Seq(encoder, decoder, device).to(device)

    optimizer = torch.optim.Adam(model.parameters(), **cfg["optimizer"])
    criterion = Seq2SeqLoss(**cfg["loss"])
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    # 5. Gestion des Checkpoints (Reprise de l'entraînement)
    checkpoint_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), cfg["training"]["checkpoint_dir"]))
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    latest_checkpoint = get_latest_checkpoint(checkpoint_dir)
    start_epoch = 1

    if latest_checkpoint:
        print(f"🔄 Checkpoint trouvé : {os.path.basename(latest_checkpoint)}. Reprise de l'entraînement...")
        checkpoint = torch.load(latest_checkpoint, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
    else:
        print("🆕 Aucun checkpoint trouvé. Début d'un nouvel entraînement.")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"🧠 Paramètres entraînables : {n_params:,}")

    # 6. Boucle d'entraînement
    total_epochs = cfg["training"]["n_epochs"]
    every = cfg["training"]["checkpoint_every"]

    for epoch in range(start_epoch, total_epochs + 1):
        loss = train_epoch(
            model, train_loader, optimizer, criterion,
            clip=cfg["training"]["clip"], device=device, scaler=scaler
        )
        print(f"📈 Epoch {epoch:02d}/{total_epochs} | Loss : {loss:.4f}")

        # Sauvegarde
        if epoch % every == 0:
            path = os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch:02d}.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": loss,
            }, path)
            print(f"💾 Checkpoint sauvegardé : {os.path.basename(path)}")

if __name__ == "__main__":
    main()