from agents.calql import CalQLAgent
from agents.fql import FQLAgent
from agents.ifql import IFQLAgent
from agents.iql import IQLAgent
from agents.rebrac import ReBRACAgent
from agents.rlpd import RLPDAgent
from agents.sac import SACAgent

agents = dict(
    calql=CalQLAgent,
    fql=FQLAgent,
    ifql=IFQLAgent,
    iql=IQLAgent,
    rebrac=ReBRACAgent,
    rlpd=RLPDAgent,
    sac=SACAgent,
)

