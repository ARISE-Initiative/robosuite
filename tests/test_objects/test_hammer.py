import robosuite as suite


def test_hammer_mass_is_realistic():
    for env_name in ("TwoArmHandover", "TwoArmTransport"):
        for seed in range(5):
            env = suite.make(
                env_name,
                robots=["Panda", "Panda"],
                has_renderer=False,
                has_offscreen_renderer=False,
                use_camera_obs=False,
                seed=seed,
            )
            env.reset()
            model = env.sim.model
            hammer = env.hammer if env_name == "TwoArmHandover" else env.transport.payload
            mass = model.body_mass[model.body_name2id(hammer.root_body)]
            env.close()
            assert 0.3 < mass < 1.0, (env_name, seed, mass)
