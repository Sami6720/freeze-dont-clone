import sys
import jax
import jax.numpy as jnp

from agents import agents
from agents.calql import get_config as get_calql_config
from agents.sac import get_config as get_sac_config
from agents.rlpd import get_config as get_rlpd_config
from agents.fql import get_config as get_fql_config
from agents.ifql import get_config as get_ifql_config
from agents.rebrac import get_config as get_rebrac_config


config_getters = {
    'calql': get_calql_config,
    'sac': get_sac_config,
    'rlpd': get_rlpd_config,
    'fql': get_fql_config,
    'ifql': get_ifql_config,
    'rebrac': get_rebrac_config,
}


def run_tests():
    batch_size = 64
    obs_dim = 10
    action_dim = 4

    ex_obs = jnp.ones((batch_size, obs_dim))
    ex_act = jnp.ones((batch_size, action_dim))

    test_batch = {
        'observations': ex_obs,
        'actions': ex_act,
        'rewards': jnp.ones((batch_size,)),
        'masks': jnp.ones((batch_size,)),
        'terminals': jnp.zeros((batch_size,)),
        'next_observations': ex_obs,
        'next_actions': ex_act,
        'mc_returns': jnp.zeros((batch_size,)),
    }

    for name, agent_cls in agents.items():
        if name not in config_getters:
            continue

        print(f"\n================ Testing Agent: {name} ================")
        config = config_getters[name]()
        # Keep small network dimensions for fast testing
        config['actor_hidden_dims'] = (32, 32)
        if 'value_hidden_dims' in config:
            config['value_hidden_dims'] = (32, 32)

        agent = agent_cls.create(seed=0, ex_observations=ex_obs, ex_actions=ex_act, config=config)
        print(f"[{name}] Agent successfully created.")

        # Test 1: Standard update (backward compatibility)
        print(f"[{name}] Running standard update...")
        if name in ['fql', 'ifql', 'calql', 'rebrac']:
            new_agent, info_std = agent.update(test_batch, is_online=True)
        else:
            new_agent, info_std = agent.update(test_batch)
        assert len(info_std) > 0, f"[{name}] Standard update returned empty info"
        print(f"[{name}] Standard update PASSED. Info keys: {len(info_std)}")

        # Test 2: Decoupled update_high_utd with utd_critic=4, utd_actor=1
        print(f"[{name}] Running update_high_utd (critic=4, actor=1)...")
        new_agent, info_high = agent.update_high_utd(
            test_batch,
            utd_ratio_critic=4,
            utd_ratio_actor=1,
            is_online=True,
        )
        assert len(info_high) > 0, f"[{name}] High UTD update returned empty info"
        critic_keys = [k for k in info_high if 'critic' in k or 'value' in k]
        actor_keys = [k for k in info_high if 'actor' in k]
        print(f"[{name}] (critic=4, actor=1) PASSED. Critic keys: {len(critic_keys)}, Actor keys: {len(actor_keys)}")

        # Test 3: Decoupled update_high_utd with utd_critic=2, utd_actor=2
        print(f"[{name}] Running update_high_utd (critic=2, actor=2)...")
        new_agent, info_sym = agent.update_high_utd(
            test_batch,
            utd_ratio_critic=2,
            utd_ratio_actor=2,
            is_online=True,
        )
        assert len(info_sym) > 0, f"[{name}] Symmetric high UTD update returned empty info"
        print(f"[{name}] (critic=2, actor=2) PASSED.")

        # Test 4: update_high_utd with critic=4, actor=0 (e.g. delayed actor)
        print(f"[{name}] Running update_high_utd (critic=4, actor=0)...")
        new_agent, info_c_only = agent.update_high_utd(
            test_batch,
            utd_ratio_critic=4,
            utd_ratio_actor=0,
            is_online=True,
        )
        assert len(info_c_only) > 0, f"[{name}] Critic-only high UTD update returned empty info"
        actor_loss_keys = [k for k in info_c_only if k.startswith('actor/')]
        assert len(actor_loss_keys) == 0, f"[{name}] Expected 0 actor loss keys when actor=0, got {actor_loss_keys}"
        print(f"[{name}] (critic=4, actor=0) PASSED.")

    # Test 5: Canonical WSRL configuration (10 critics, subsample 2) for calql and sac
    for wsrl_name in ['calql', 'sac']:
        print(f"\n================ Testing Canonical WSRL on: {wsrl_name} (num_qs=10, subsample=2) ================")
        config = config_getters[wsrl_name]()
        config['actor_hidden_dims'] = (32, 32)
        if 'value_hidden_dims' in config:
            config['value_hidden_dims'] = (32, 32)
        config['num_qs'] = 10
        config['critic_subsample_size'] = 2

        agent = agents[wsrl_name].create(seed=0, ex_observations=ex_obs, ex_actions=ex_act, config=config)
        first_param = jax.tree_util.tree_leaves(agent.network.params['modules_critic'])[0]
        assert first_param.shape[0] == 10, f"Expected 10 critics, got shape {first_param.shape}"

        print(f"[{wsrl_name}] Running update_high_utd with 10 critics and subsample 2 (critic=4, actor=1)...")
        new_agent, info_wsrl = agent.update_high_utd(
            test_batch,
            utd_ratio_critic=4,
            utd_ratio_actor=1,
            is_online=True,
        )
        assert len(info_wsrl) > 0, f"[{wsrl_name}] Canonical WSRL update returned empty info"
        print(f"[{wsrl_name}] Canonical WSRL (10 critics, subsample 2, UTD 4:1) PASSED.")

    print("\n========================================================")
    print("ALL AGENTS PASSED ALL HIGH-UTD DECOUPLED & WSRL ENSEMBLE TESTS!")
    print("========================================================\n")


if __name__ == '__main__':
    run_tests()
