def build_causal_config(args):
    market = str(args.market_name).lower()

    if market == 'snp500':
        gcn_dim = 192
        encoder_dim = 192
        stock_embed_dim = 192
    elif market == 'nikkei':
        gcn_dim = 320
        encoder_dim = 256
        stock_embed_dim = 256
    elif market == 'csi500':
        gcn_dim = 320
        encoder_dim = 256
        stock_embed_dim = 256

    return {
        'input_time': args.input_window,
        'output_time': args.output_window,
        'gcn_dim': gcn_dim,
        'encoder_dim': encoder_dim,
        'stock_embed_dim': stock_embed_dim,
        'cheby_k': 2
    }


def select_model(model_name, args, data_feature, device):
    if model_name == 'DcRank':
        from models.DcRank import DcRank
        config = build_causal_config(args)
        model = DcRank(config=config, data_feature=data_feature).to(device)

    else:
        raise NotImplementedError(f"Model {model_name} not implemented")

    return model
