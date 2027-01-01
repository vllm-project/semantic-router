export interface WorkGroupPerson {
  name: string
  avatar: string
  profile: string
}

export interface WorkGroup {
  id: string
  name: string
  label: string
  charterIssue: number
  goal: string
  scope: string[]
  leads?: WorkGroupPerson[]
  members?: WorkGroupPerson[]
}

export const workGroups: WorkGroup[] = [
  {
    id: 'mom-routing',
    name: 'MoM & Routing',
    label: 'wg/mom-routing',
    charterIssue: 2965,
    goal: 'Build measurable and continuously improving model pools, recipes, and multi-model routing.',
    scope: [
      'Model pools, recipes, and lifecycle',
      'Multi-model collaboration algorithms and strategies',
      'Model-pool optimization and cross-model efficiency',
    ],
    leads: [
      {
        name: 'Xunzhuo Liu',
        avatar: 'https://github.com/Xunzhuo.png',
        profile: 'https://github.com/Xunzhuo',
      },
      {
        name: 'Alex Jia',
        avatar: 'https://github.com/yaojiejia.png',
        profile: 'https://github.com/yaojiejia',
      },
    ],
    members: [
      {
        name: 'Haichen Zhang',
        avatar: '/img/team/haichen.jpeg',
        profile: 'https://github.com/haic0',
      },
      {
        name: 'raghavchitkara',
        avatar: 'https://github.com/raghavchitkara36.png',
        profile: 'https://github.com/raghavchitkara36',
      },
      {
        name: 'Cerdore',
        avatar: 'https://github.com/Cerdore.png',
        profile: 'https://github.com/Cerdore',
      },
      {
        name: 'Ramakrishnan Sathyavageeswaran',
        avatar: 'https://github.com/ramkrishs.png',
        profile: 'https://github.com/ramkrishs',
      },
      {
        name: 'Chlins Zhang',
        avatar: 'https://github.com/chlins.png',
        profile: 'https://github.com/chlins',
      },
      {
        name: 'Hui Ding',
        avatar: 'https://github.com/truddy0.png',
        profile: 'https://github.com/truddy0',
      },
      {
        name: 'DAI0818',
        avatar: 'https://github.com/daii-0818.png',
        profile: 'https://github.com/daii-0818',
      },
      {
        name: 'Nanasis',
        avatar: 'https://github.com/nanasis.png',
        profile: 'https://github.com/nanasis',
      },
      {
        name: 'Hao Zhu',
        avatar: 'https://github.com/anguszzzz.png',
        profile: 'https://github.com/anguszzzz',
      },
      {
        name: 'PepperoniBlvd',
        avatar: 'https://github.com/PepperoniBlvd.png',
        profile: 'https://github.com/PepperoniBlvd',
      },
      {
        name: 'Aditya Jha',
        avatar: 'https://github.com/ima-helikoptaaa.png',
        profile: 'https://github.com/ima-helikoptaaa',
      },
      {
        name: 'Snorf Yang',
        avatar: 'https://github.com/snorfyang.png',
        profile: 'https://github.com/snorfyang',
      },
      {
        name: 'Abhinav Mahajan',
        avatar: 'https://github.com/abhinav-m22.png',
        profile: 'https://github.com/abhinav-m22',
      },
      {
        name: 'ZiY1Ming',
        avatar: 'https://github.com/Zi-Yi-Ming.png',
        profile: 'https://github.com/Zi-Yi-Ming',
      },
      {
        name: 'Xiao Liu',
        avatar: 'https://github.com/liuxiaocs7.png',
        profile: 'https://github.com/liuxiaocs7',
      },
      {
        name: 'cxf2015',
        avatar: 'https://github.com/cxf2015.png',
        profile: 'https://github.com/cxf2015',
      },
      {
        name: 'darknight054',
        avatar: 'https://github.com/darknight054.png',
        profile: 'https://github.com/darknight054',
      },
      {
        name: 'Samson Liu',
        avatar: 'https://github.com/samsonliu11.png',
        profile: 'https://github.com/samsonliu11',
      },
    ],
  },
  {
    id: 'router-models-inference-runtime',
    name: 'Router Models & Inference Runtime',
    label: 'wg/router-models-inference-runtime',
    charterIssue: 2966,
    goal: 'Improve Router Models and provide an extensible inference runtime for the model ecosystem.',
    scope: [
      'Built-in model post-training and release',
      'Router-native model families beyond BERT',
      'Self-improvement, fine-tuning, and runtime contracts',
    ],
    leads: [
      {
        name: 'Kun-Tai Wu',
        avatar: 'https://github.com/WUKUNTAI-0211.png',
        profile: 'https://github.com/WUKUNTAI-0211',
      },
      {
        name: 'Theo Hsiung',
        avatar: 'https://github.com/theohsiung.png',
        profile: 'https://github.com/theohsiung',
      },
      {
        name: 'Ádám Kovács',
        avatar: 'https://github.com/adaamko.png',
        profile: 'https://github.com/adaamko',
      },
      {
        name: 'Ramakrishnan Sathyavageeswaran',
        avatar: 'https://github.com/ramkrishs.png',
        profile: 'https://github.com/ramkrishs',
      },
      {
        name: 'Park Soobin',
        avatar: 'https://github.com/subin9.png',
        profile: 'https://github.com/subin9',
      },
      {
        name: 'Alex Jia',
        avatar: 'https://github.com/yaojiejia.png',
        profile: 'https://github.com/yaojiejia',
      },
      {
        name: 'Guan-Ming Chiu',
        avatar: 'https://github.com/guan404ming.png',
        profile: 'https://github.com/guan404ming',
      },
      {
        name: 'Binbin Zhang',
        avatar: 'https://github.com/Bevisy.png',
        profile: 'https://github.com/Bevisy',
      },
    ],
    members: [
      {
        name: 'raghavchitkara',
        avatar: 'https://github.com/raghavchitkara36.png',
        profile: 'https://github.com/raghavchitkara36',
      },
      {
        name: 'Chlins Zhang',
        avatar: 'https://github.com/chlins.png',
        profile: 'https://github.com/chlins',
      },
      {
        name: 'bugkeep',
        avatar: 'https://github.com/bugkeep.png',
        profile: 'https://github.com/bugkeep',
      },
      {
        name: 'JiaoliangYu',
        avatar: 'https://github.com/JiaoliangYu.png',
        profile: 'https://github.com/JiaoliangYu',
      },
      {
        name: 'Xuetao Li',
        avatar: 'https://github.com/Alanxtl.png',
        profile: 'https://github.com/Alanxtl',
      },
      {
        name: 'Nanasis',
        avatar: 'https://github.com/nanasis.png',
        profile: 'https://github.com/nanasis',
      },
      {
        name: 'karthikeyan1592',
        avatar: 'https://github.com/karthikeyan1592.png',
        profile: 'https://github.com/karthikeyan1592',
      },
      {
        name: 'Haoyu Jing',
        avatar: 'https://github.com/PharosEast.png',
        profile: 'https://github.com/PharosEast',
      },
      {
        name: 'lawin',
        avatar: 'https://github.com/lawin-steve.png',
        profile: 'https://github.com/lawin-steve',
      },
      {
        name: 'wuli666',
        avatar: 'https://github.com/wuli666.png',
        profile: 'https://github.com/wuli666',
      },
      {
        name: 'Nandini Hoblidar',
        avatar: 'https://github.com/nhoblidar.png',
        profile: 'https://github.com/nhoblidar',
      },
      {
        name: 'Paperlz',
        avatar: 'https://github.com/Paperlz.png',
        profile: 'https://github.com/Paperlz',
      },
      {
        name: 'Ankit Jha',
        avatar: 'https://github.com/ankit373.png',
        profile: 'https://github.com/ankit373',
      },
      {
        name: 'Abhijit Roy',
        avatar: 'https://github.com/Roy214.png',
        profile: 'https://github.com/Roy214',
      },
      {
        name: 'ZiY1Ming',
        avatar: 'https://github.com/Zi-Yi-Ming.png',
        profile: 'https://github.com/Zi-Yi-Ming',
      },
      {
        name: 'Alex Weng',
        avatar: 'https://github.com/Alex-Wengg.png',
        profile: 'https://github.com/Alex-Wengg',
      },
      {
        name: 'YITIEN TSAI',
        avatar: 'https://github.com/alexbuuuuuu.png',
        profile: 'https://github.com/alexbuuuuuu',
      },
      {
        name: 'DeveshValluru',
        avatar: 'https://github.com/DeveshValluru.png',
        profile: 'https://github.com/DeveshValluru',
      },
      {
        name: 'swappy',
        avatar: 'https://github.com/rycerzes.png',
        profile: 'https://github.com/rycerzes',
      },
      {
        name: 'Anup Sharma',
        avatar: 'https://github.com/TwilightTechie.png',
        profile: 'https://github.com/TwilightTechie',
      },
      {
        name: 'Divyansh Lalotra',
        avatar: 'https://github.com/nej1gotnochill.png',
        profile: 'https://github.com/nej1gotnochill',
      },
      {
        name: 'Henry Chen',
        avatar: 'https://github.com/henry3260.png',
        profile: 'https://github.com/henry3260',
      },
      {
        name: 'Xiao Liu',
        avatar: 'https://github.com/liuxiaocs7.png',
        profile: 'https://github.com/liuxiaocs7',
      },
      {
        name: 'cxf2015',
        avatar: 'https://github.com/cxf2015.png',
        profile: 'https://github.com/cxf2015',
      },
      {
        name: 'Sanchar127',
        avatar: 'https://github.com/Sanchar127.png',
        profile: 'https://github.com/Sanchar127',
      },
      {
        name: 'darknight054',
        avatar: 'https://github.com/darknight054.png',
        profile: 'https://github.com/darknight054',
      },
      {
        name: 'WEIXILIN',
        avatar: 'https://github.com/WEIXILIN0307.png',
        profile: 'https://github.com/WEIXILIN0307',
      },
      {
        name: 'Kolade Fajimi',
        avatar: 'https://github.com/koladefaj.png',
        profile: 'https://github.com/koladefaj',
      },
      {
        name: 'Arnab Mandal',
        avatar: 'https://github.com/arnabwithab.png',
        profile: 'https://github.com/arnabwithab',
      },
    ],
  },
  {
    id: 'data-plane-networking',
    name: 'Data Plane & Networking',
    label: 'wg/data-plane-networking',
    charterIssue: 2967,
    goal: 'Run a portable and reliable online request path across standalone and gateway-integrated deployments.',
    scope: [
      'OpenAI-compatible standalone data plane',
      'Envoy ExtProc, gateways, and networking integrations',
      'Performance optimization, streaming, dispatch, retries, and telemetry',
    ],
    leads: [
      {
        name: 'Yang Wu',
        avatar: 'https://github.com/drivebyer.png',
        profile: 'https://github.com/drivebyer',
      },
      {
        name: 'Xunzhuo Liu',
        avatar: 'https://github.com/Xunzhuo.png',
        profile: 'https://github.com/Xunzhuo',
      },
      {
        name: 'Abhinav Mahajan',
        avatar: 'https://github.com/abhinav-m22.png',
        profile: 'https://github.com/abhinav-m22',
      },
      {
        name: 'Stefan Wang',
        avatar: 'https://github.com/1fanwang.png',
        profile: 'https://github.com/1fanwang',
      },
      {
        name: 'Binbin Zhang',
        avatar: 'https://github.com/Bevisy.png',
        profile: 'https://github.com/Bevisy',
      },
    ],
    members: [
      {
        name: 'raghavchitkara',
        avatar: 'https://github.com/raghavchitkara36.png',
        profile: 'https://github.com/raghavchitkara36',
      },
      {
        name: 'Zireael',
        avatar: 'https://github.com/ZireaelK.png',
        profile: 'https://github.com/ZireaelK',
      },
      {
        name: 'Hikari',
        avatar: 'https://github.com/altale.png',
        profile: 'https://github.com/altale',
      },
      {
        name: 'Xuge',
        avatar: 'https://github.com/xuuuge.png',
        profile: 'https://github.com/xuuuge',
      },
      {
        name: 'Apricooooot',
        avatar: 'https://github.com/Apricooooot.png',
        profile: 'https://github.com/Apricooooot',
      },
      {
        name: 'Subhadeep Chandra',
        avatar: 'https://github.com/subhadeepchandra1.png',
        profile: 'https://github.com/subhadeepchandra1',
      },
      {
        name: 'Colin McNamara',
        avatar: 'https://github.com/colinmcnamara.png',
        profile: 'https://github.com/colinmcnamara',
      },
      {
        name: 'Paramveer singh',
        avatar: 'https://github.com/Paramveersingh-S.png',
        profile: 'https://github.com/Paramveersingh-S',
      },
      {
        name: 'ZiY1Ming',
        avatar: 'https://github.com/Zi-Yi-Ming.png',
        profile: 'https://github.com/Zi-Yi-Ming',
      },
      {
        name: 'Xiao Liu',
        avatar: 'https://github.com/liuxiaocs7.png',
        profile: 'https://github.com/liuxiaocs7',
      },
      {
        name: 'Sohom chakraborty',
        avatar: 'https://github.com/sohom-cs.png',
        profile: 'https://github.com/sohom-cs',
      },
    ],
  },
  {
    id: 'enterprise-environment',
    name: 'Enterprise & Environment',
    label: 'wg/enterprise-environment',
    charterIssue: 2968,
    goal: 'Deliver production-grade security, operations, and deployments across supported environments and hardware.',
    scope: [
      'Management authentication, authorization, identity integration, and audit',
      'Existing Insights, production observability, workload simulation, and capacity planning',
      'Stable, scalable deployment APIs and reference stacks',
      'Multi-environment and multi-hardware support',
    ],
    leads: [
      {
        name: 'Aayush Saini',
        avatar: 'https://github.com/AayushSaini101.png',
        profile: 'https://github.com/AayushSaini101',
      },
      {
        name: 'Akshay Viswanathan',
        avatar: 'https://github.com/akshayv.png',
        profile: 'https://github.com/akshayv',
      },
      {
        name: 'Abhinav Mahajan',
        avatar: 'https://github.com/abhinav-m22.png',
        profile: 'https://github.com/abhinav-m22',
      },
    ],
    members: [
      {
        name: 'Aakanksha Bhende',
        avatar: 'https://github.com/aakankshabhende.png',
        profile: 'https://github.com/aakankshabhende',
      },
      {
        name: 'Pranav Thakur',
        avatar: 'https://github.com/pranavthakur0-0.png',
        profile: 'https://github.com/pranavthakur0-0',
      },
      {
        name: 'kzos',
        avatar: 'https://github.com/kzos.png',
        profile: 'https://github.com/kzos',
      },
      {
        name: 'Ankit Jha',
        avatar: 'https://github.com/ankit373.png',
        profile: 'https://github.com/ankit373',
      },
      {
        name: 'zdy782',
        avatar: 'https://github.com/zdy782.png',
        profile: 'https://github.com/zdy782',
      },
      {
        name: 'lyy26299',
        avatar: 'https://github.com/lyy26299.png',
        profile: 'https://github.com/lyy26299',
      },
      {
        name: 'Henry Chen',
        avatar: 'https://github.com/henry3260.png',
        profile: 'https://github.com/henry3260',
      },
    ],
  },
  {
    id: 'agentic-context',
    name: 'Agentic & Context',
    label: 'wg/agentic-context',
    charterIssue: 2987,
    goal: 'Optimize bounded context, memory, and session continuity for long-running and agentic workloads.',
    scope: [
      'Context optimization, prompt-visible memory, and session state',
      'Session budgets, tool-loop continuity, and safe model or workflow switching',
      'Typed agent-aware boundaries and bounded collaboration receipts for external runtimes',
    ],
    leads: [
      {
        name: 'Xunzhuo Liu',
        avatar: 'https://github.com/Xunzhuo.png',
        profile: 'https://github.com/Xunzhuo',
      },
      {
        name: 'Aayush Saini',
        avatar: 'https://github.com/AayushSaini101.png',
        profile: 'https://github.com/AayushSaini101',
      },
      {
        name: 'Abhinav Mahajan',
        avatar: 'https://github.com/abhinav-m22.png',
        profile: 'https://github.com/abhinav-m22',
      },
      {
        name: 'Alex Jia',
        avatar: 'https://github.com/yaojiejia.png',
        profile: 'https://github.com/yaojiejia',
      },
      {
        name: 'Stefan Wang',
        avatar: 'https://github.com/1fanwang.png',
        profile: 'https://github.com/1fanwang',
      },
      {
        name: 'Binbin Zhang',
        avatar: 'https://github.com/Bevisy.png',
        profile: 'https://github.com/Bevisy',
      },
    ],
    members: [
      {
        name: 'Shrek Luzz',
        avatar: 'https://github.com/Zheng-Lu.png',
        profile: 'https://github.com/Zheng-Lu',
      },
      {
        name: 'Ethan Jiang',
        avatar: 'https://github.com/ethanjyx.png',
        profile: 'https://github.com/ethanjyx',
      },
      {
        name: 'Pranav Thakur',
        avatar: 'https://github.com/pranavthakur0-0.png',
        profile: 'https://github.com/pranavthakur0-0',
      },
      {
        name: 'Jinwu',
        avatar: 'https://github.com/ayrnb.png',
        profile: 'https://github.com/ayrnb',
      },
      {
        name: 'Krito.',
        avatar: 'https://github.com/Kritoooo.png',
        profile: 'https://github.com/Kritoooo',
      },
      {
        name: 'PepperoniBlvd',
        avatar: 'https://github.com/PepperoniBlvd.png',
        profile: 'https://github.com/PepperoniBlvd',
      },
      {
        name: 'Jialiang An',
        avatar: 'https://github.com/bookSiYi1412.png',
        profile: 'https://github.com/bookSiYi1412',
      },
      {
        name: 'Sohom chakraborty',
        avatar: 'https://github.com/sohom-cs.png',
        profile: 'https://github.com/sohom-cs',
      },
    ],
  },
  {
    id: 'developer-experience-ecosystem',
    name: 'Developer Experience & Ecosystem',
    label: 'wg/developer-experience-ecosystem',
    charterIssue: 2970,
    goal: 'Make vLLM Semantic Router easy to adopt, configure, extend, diagnose, and contribute to.',
    scope: [
      'First-run CLI, configuration, recipes, errors, and troubleshooting',
      'Dashboard workflows built on canonical Router and deployment contracts',
      'Reviewed agent-assisted workflows, documentation, localization, and ecosystem guides',
    ],
    leads: [
      {
        name: 'Aayush Saini',
        avatar: 'https://github.com/AayushSaini101.png',
        profile: 'https://github.com/AayushSaini101',
      },
      {
        name: 'Wilson Wu',
        avatar: 'https://github.com/wilsonwu.png',
        profile: 'https://github.com/wilsonwu',
      },
      {
        name: 'Abhinav Mahajan',
        avatar: 'https://github.com/abhinav-m22.png',
        profile: 'https://github.com/abhinav-m22',
      },
    ],
    members: [
      {
        name: 'Mahdi Ghodsi',
        avatar: 'https://github.com/Mahdi-CV.png',
        profile: 'https://github.com/Mahdi-CV',
      },
      {
        name: 'Aakanksha Bhende',
        avatar: 'https://github.com/aakankshabhende.png',
        profile: 'https://github.com/aakankshabhende',
      },
      {
        name: 'Eda Zhou',
        avatar: 'https://github.com/edamamez.png',
        profile: 'https://github.com/edamamez',
      },
      {
        name: 'ZiYiMing',
        avatar: 'https://github.com/Zi-Yi-Ming.png',
        profile: 'https://github.com/Zi-Yi-Ming',
      },
      {
        name: 'Alex Weng',
        avatar: 'https://github.com/Alex-Wengg.png',
        profile: 'https://github.com/Alex-Wengg',
      },
      {
        name: 'Rudraksh Karpe',
        avatar: 'https://github.com/rudrakshkarpe.png',
        profile: 'https://github.com/rudrakshkarpe',
      },
      {
        name: 'Xiao Liu',
        avatar: 'https://github.com/liuxiaocs7.png',
        profile: 'https://github.com/liuxiaocs7',
      },
      {
        name: 'Hardik Thapar',
        avatar: 'https://github.com/hardik-thapar.png',
        profile: 'https://github.com/hardik-thapar',
      },
    ],
  },
  {
    id: 'evaluation-quality',
    name: 'Evaluation & Quality',
    label: 'wg/evaluation-quality',
    charterIssue: 2969,
    goal: 'Make every supported capability measurable and every change verifiable.',
    scope: [
      'Decision-level routing and first-class MoM evaluation',
      'Performance coverage, reports, baselines, and hardware qualification',
      'CI, behavioral E2E, compatibility, security, and regression gates',
    ],
    leads: [
      {
        name: 'Xunzhuo Liu',
        avatar: 'https://github.com/Xunzhuo.png',
        profile: 'https://github.com/Xunzhuo',
      },
      {
        name: 'FAUST',
        avatar: 'https://github.com/FAUST-BENCHOU.png',
        profile: 'https://github.com/FAUST-BENCHOU',
      },
    ],
    members: [
      {
        name: 'Nanasis',
        avatar: 'https://github.com/nanasis.png',
        profile: 'https://github.com/nanasis',
      },
      {
        name: 'pikachu',
        avatar: 'https://github.com/yu3zhang1.png',
        profile: 'https://github.com/yu3zhang1',
      },
      {
        name: 'Rishabh Sinha',
        avatar: 'https://github.com/rishabhsinha17.png',
        profile: 'https://github.com/rishabhsinha17',
      },
      {
        name: 'Xiaoxian(Gavin) Wang',
        avatar: 'https://github.com/gavinkvx.png',
        profile: 'https://github.com/gavinkvx',
      },
      {
        name: 'Haoyu Jing',
        avatar: 'https://github.com/PharosEast.png',
        profile: 'https://github.com/PharosEast',
      },
      {
        name: 'ZiY1Ming',
        avatar: 'https://github.com/Zi-Yi-Ming.png',
        profile: 'https://github.com/Zi-Yi-Ming',
      },
      {
        name: 'Anup Sharma',
        avatar: 'https://github.com/TwilightTechie.png',
        profile: 'https://github.com/TwilightTechie',
      },
      {
        name: '1_x7',
        avatar: 'https://github.com/LiXuanqi.png',
        profile: 'https://github.com/LiXuanqi',
      },
      {
        name: 'Xiao Liu',
        avatar: 'https://github.com/liuxiaocs7.png',
        profile: 'https://github.com/liuxiaocs7',
      },
      {
        name: 'Sanchar127',
        avatar: 'https://github.com/Sanchar127.png',
        profile: 'https://github.com/Sanchar127',
      },
    ],
  },
]
