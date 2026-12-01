optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=1e-3,
    weight_decay=1e-4,
)

for epoch in range(num_epochs):
    # 学習初期は Gnet が未収束なので、蒸留重みを徐々に上げる（ウォームアップ）
    lam_distill = 0.5 * min(1.0, epoch / 20.0)

    for x in dataloader:  # x: (B, 3, T, V)
        x_v1 = augment_skeleton_weak(x)    # 回転・微小スケールなど
        x_v2 = augment_skeleton_strong(x)  # せん断・時間クロップなど
        mask = sample_tube_or_block_mask(x_v2.shape, ratio=0.80)  # (B, 1, T, V)

        loss, logs = model(x_v1, x_v2, mask, lambdas=(1.0, lam_distill, 1.0))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 各ステップ後に EMA 教師を更新
        model.update_ema(momentum=0.996)